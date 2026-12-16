"""Tests for the durable canonical action lifecycle."""

import ast
import hashlib
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from marrow.memory.sqlite_store import DB_SCHEMA_VERSION, open_store
from marrow.runtime.actions import (
    ActionExecutor,
    ActionInProgress,
    ActionOutcomeUnknown,
    ActionRecoveryRequired,
    ActionReconciliation,
    EnvironmentActionAdapter,
    decode_environment_result,
)


class _Adapter:
    adapter_id = "test.adapter"
    effect_guarantee = "irreversible"

    def __init__(self):
        self.dispatches = []
        self.resolution = "applied"

    def dispatch(self, request):
        self.dispatches.append(request)
        return {"effect_id": request.action_id, "value": request.payload["value"]}

    def reconcile(self, request):
        return ActionReconciliation(
            self.resolution,
            {"source": "test adapter", "attempt": request.attempt},
            {"effect_id": request.action_id} if self.resolution == "applied" else None,
        )


class _TestReconciliationAuthorizer:
    def __init__(self, allowed):
        self.allowed = allowed
        self.calls = []

    def authorize_action_reconciliation(self, **details):
        self.calls.append(("action", details))
        return self.allowed

    def authorize_episode_abandonment(self, **details):
        self.calls.append(("episode", details))
        return self.allowed


class TestActionExecutor(unittest.TestCase):
    def test_production_environment_reset_and_step_calls_use_the_canonical_adapter(self):
        repository_root = Path(__file__).resolve().parents[2]
        production_paths = (
            "marrow/core/tick.py",
            "marrow/hands/exec.py",
            "marrow/embodiment/tools.py",
            "marrow/epistemic/organism.py",
            "marrow/unified_organism.py",
            "marrow/runtime/kernel.py",
        )
        bypasses = []
        for relative_path in production_paths:
            path = repository_root / relative_path
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr not in {"reset", "step"}:
                    continue
                receiver = node.func.value
                if (
                    isinstance(receiver, ast.Name)
                    and receiver.id in {"env", "environment"}
                ) or (
                    isinstance(receiver, ast.Attribute)
                    and receiver.attr in {"env", "environment", "_env", "_environment"}
                ):
                    bypasses.append(f"{relative_path}:{node.lineno}:{node.func.attr}")

        self.assertEqual(bypasses, [])

        adapter_path = repository_root / "marrow/runtime/actions.py"
        adapter_tree = ast.parse(
            adapter_path.read_text(encoding="utf-8"),
            filename=str(adapter_path),
        )
        adapter_class = next(
            node
            for node in adapter_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "EnvironmentActionAdapter"
        )
        adapter_calls = [
            node.func.attr
            for node in ast.walk(adapter_class)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"reset", "step"}
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "environment"
        ]
        self.assertCountEqual(adapter_calls, ["reset", "step"])

    def test_existing_version_one_database_migrates_to_action_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            connection = sqlite3.connect(db_path)
            try:
                connection.execute("PRAGMA user_version=1")
            finally:
                connection.close()
            with open_store(db_path) as store:
                self.assertEqual(store.schema_version(), DB_SCHEMA_VERSION)
                columns = {
                    row["name"]
                    for row in store._conn.execute("PRAGMA table_info(action_intents)")
                }
                self.assertIn("guarantee_evidence_json", columns)
                self.assertIn("episode_scope_id", columns)

    def test_existing_version_three_journal_migrates_episode_scope_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy-v3.db"
            connection = sqlite3.connect(db_path)
            try:
                connection.execute(
                    """CREATE TABLE action_intents (
                        action_id TEXT PRIMARY KEY,
                        adapter_id TEXT NOT NULL,
                        payload_digest TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        effect_guarantee TEXT NOT NULL,
                        guarantee_evidence_json TEXT NOT NULL DEFAULT '{}',
                        idempotency_key TEXT,
                        status TEXT NOT NULL,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        result_json TEXT,
                        error TEXT,
                        resolution_json TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )"""
                )
                connection.execute("PRAGMA user_version=3")
            finally:
                connection.close()

            with open_store(db_path) as store:
                columns = {
                    row["name"]
                    for row in store._conn.execute("PRAGMA table_info(action_intents)")
                }
                self.assertEqual(store.schema_version(), DB_SCHEMA_VERSION)
                self.assertIn("episode_scope_id", columns)

    def test_stronger_adapter_guarantees_require_evidence(self):
        class UnsupportedGuarantee:
            adapter_id = "test.unverified"
            effect_guarantee = "idempotent"

            def dispatch(self, _request):
                return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            with self.assertRaisesRegex(ValueError, "must provide evidence"):
                executor.register(UnsupportedGuarantee())

    def test_acknowledged_duplicate_returns_persisted_result_without_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)

            first = executor.execute("a-1", adapter.adapter_id, {"value": 7})
            duplicate = executor.execute("a-1", adapter.adapter_id, {"value": 7})

            self.assertEqual(first.status, "ACKNOWLEDGED")
            self.assertEqual(duplicate.result, {"effect_id": "a-1", "value": 7})
            self.assertEqual(len(adapter.dispatches), 1)
            self.assertEqual(
                [event["to_status"] for event in store.action_event_history("a-1")],
                ["PREPARED", "DISPATCHING", "ACKNOWLEDGED"],
            )

    def test_concurrent_same_action_claim_dispatches_only_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "actions.db"
            with open_store(db_path):
                create_barrier = threading.Barrier(2)
                dispatch_started = threading.Event()
                release_dispatch = threading.Event()
                dispatches = []

                class BarrierStore:
                    def __init__(self, wrapped_store):
                        self._store = wrapped_store

                    def __getattr__(self, name):
                        return getattr(self._store, name)

                    def create_action_intent(self, **kwargs):
                        intent = self._store.create_action_intent(**kwargs)
                        create_barrier.wait(timeout=5)
                        return intent

                class BlockingAdapter:
                    adapter_id = "concurrent-action"
                    effect_guarantee = "irreversible"
                    guarantee_evidence = {}

                    def dispatch(self, request):
                        dispatches.append(request.action_id)
                        dispatch_started.set()
                        if not release_dispatch.wait(5):
                            raise TimeoutError("test did not release action dispatch")
                        return {"completed": True}

                adapter = BlockingAdapter()
                outcomes = []
                outcome_lock = threading.Lock()

                def execute():
                    try:
                        with open_store(db_path) as store:
                            executor = ActionExecutor(BarrierStore(store))
                            executor.register(adapter)
                            result = executor.execute(
                                "concurrent-id",
                                adapter.adapter_id,
                                {"value": "same"},
                            )
                    except Exception as exc:
                        result = exc
                    with outcome_lock:
                        outcomes.append(result)

                threads = [
                    threading.Thread(target=execute)
                    for _ in range(2)
                ]
                for thread in threads:
                    thread.start()

                started = dispatch_started.wait(5)
                if not started:
                    release_dispatch.set()
                    for thread in threads:
                        thread.join(6)
                    self.fail(f"neither caller dispatched; outcomes={outcomes!r}")
                for _ in range(100):
                    with outcome_lock:
                        rejected = [
                            result for result in outcomes if isinstance(result, Exception)
                        ]
                    if rejected:
                        break
                    threading.Event().wait(0.01)
                release_dispatch.set()
                for thread in threads:
                    thread.join(5)

        self.assertEqual(len(dispatches), 1)
        self.assertEqual(len(outcomes), 2)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(
            sum(isinstance(result, ActionInProgress) for result in outcomes),
            1,
            msg=f"unexpected concurrent execution results: {outcomes!r}",
        )
        self.assertEqual(
            sum(not isinstance(result, Exception) for result in outcomes),
            1,
        )

    def test_different_action_waiting_on_global_dispatch_gate_can_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "actions.db"
            dispatch_started = threading.Event()
            release_dispatch = threading.Event()
            dispatches = []
            outcomes = []

            class BlockingAdapter:
                adapter_id = "serialized-actions"
                effect_guarantee = "irreversible"
                guarantee_evidence = {}

                def dispatch(self, request):
                    dispatches.append(request.action_id)
                    if request.action_id == "first-action":
                        dispatch_started.set()
                        if not release_dispatch.wait(5):
                            raise TimeoutError("test did not release first action")
                    return {"completed": True}

            adapter = BlockingAdapter()

            def execute_first():
                try:
                    with open_store(db_path) as store:
                        executor = ActionExecutor(store)
                        executor.register(adapter)
                        outcomes.append(
                            executor.execute(
                                "first-action", adapter.adapter_id, {"value": 1}
                            )
                        )
                except Exception as exc:
                    outcomes.append(exc)

            thread = threading.Thread(target=execute_first)
            thread.start()
            try:
                self.assertTrue(dispatch_started.wait(5), "first action did not dispatch")
                with open_store(db_path) as store:
                    executor = ActionExecutor(store)
                    executor.register(adapter)
                    with self.assertRaisesRegex(RuntimeError, "must be reconciled"):
                        executor.execute(
                            "second-action", adapter.adapter_id, {"value": 2}
                        )
                    self.assertEqual(
                        store.get_action_intent("second-action")["status"],
                        "PREPARED",
                    )
            finally:
                release_dispatch.set()
                thread.join(5)

            self.assertFalse(thread.is_alive(), "first action did not finish")
            self.assertEqual(len(outcomes), 1)
            self.assertFalse(isinstance(outcomes[0], Exception), outcomes[0])

            with open_store(db_path) as store:
                executor = ActionExecutor(store)
                executor.register(adapter)
                result = executor.execute(
                    "second-action", adapter.adapter_id, {"value": 2}
                )

            self.assertEqual(result.status, "ACKNOWLEDGED")
            self.assertEqual(dispatches, ["first-action", "second-action"])

    def test_lost_acknowledgement_is_unknown_until_reconciled(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            calls = []

            def effect_then_timeout(request):
                calls.append(request.action_id)
                raise TimeoutError("acknowledgement lost after dispatch")

            adapter.dispatch = effect_then_timeout
            with self.assertRaises(ActionOutcomeUnknown) as caught:
                executor.execute("a-2", adapter.adapter_id, {"value": 9})
            self.assertEqual(caught.exception.action_id, "a-2")
            self.assertEqual(store.get_action_intent("a-2")["status"], "UNKNOWN")
            with self.assertRaises(ActionOutcomeUnknown):
                executor.execute("a-2", adapter.adapter_id, {"value": 9})
            self.assertEqual(calls, ["a-2"])

            adapter.dispatch = _Adapter.dispatch.__get__(adapter, _Adapter)
            reconciled = executor.reconcile("a-2")
            self.assertEqual(reconciled.status, "RECONCILED_APPLIED")
            self.assertEqual(reconciled.result, {"effect_id": "a-2"})
            self.assertEqual(len(calls), 1)

    def test_replay_requires_authoritative_not_applied_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            adapter.dispatch = lambda _request: (_ for _ in ()).throw(TimeoutError("lost"))
            with self.assertRaises(ActionOutcomeUnknown):
                executor.execute("a-3", adapter.adapter_id, {"value": 4})

            adapter.resolution = "not_applied"
            self.assertEqual(executor.reconcile("a-3").status, "RECONCILED_NOT_APPLIED")
            adapter.dispatch = _Adapter.dispatch.__get__(adapter, _Adapter)
            retried = executor.execute("a-3", adapter.adapter_id, {"value": 4})
            self.assertEqual(retried.status, "ACKNOWLEDGED")
            self.assertEqual(retried.result["value"], 4)
            self.assertEqual(len(adapter.dispatches), 1)

    def test_operator_reconciliation_requires_identity_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            adapter.dispatch = lambda _request: (_ for _ in ()).throw(TimeoutError("lost"))
            with self.assertRaises(ActionOutcomeUnknown):
                executor.execute("a-manual", adapter.adapter_id, {"value": 4})
            with self.assertRaisesRegex(ValueError, "reconciler"):
                executor.record_reconciliation(
                    "a-manual", "not_applied", reconciler="", evidence={"check": "x"}
                )
            with self.assertRaisesRegex(PermissionError, "trusted authorizer"):
                executor.record_reconciliation(
                    "a-manual",
                    "not_applied",
                    reconciler="operator-1",
                    evidence={"device_query": "confirmed no command"},
                )

            authorizer = _TestReconciliationAuthorizer(allowed=False)
            denied_executor = ActionExecutor(
                store, reconciliation_authorizer=authorizer
            )
            denied_executor.register(adapter)
            with self.assertRaisesRegex(PermissionError, "denied"):
                denied_executor.record_reconciliation(
                    "a-manual",
                    "not_applied",
                    reconciler="operator-1",
                    evidence={"device_query": "confirmed no command"},
                )
            self.assertEqual(store.get_action_intent("a-manual")["status"], "UNKNOWN")
            authorizer.allowed = True
            result = denied_executor.record_reconciliation(
                "a-manual",
                "not_applied",
                reconciler="operator-1",
                evidence={"device_query": "confirmed no command"},
            )
            self.assertEqual(result.status, "RECONCILED_NOT_APPLIED")
            authorization_details = authorizer.calls[-1][1]
            self.assertEqual(authorization_details["adapter_id"], adapter.adapter_id)
            self.assertNotIn("payload_json", authorization_details)

    def test_environment_acknowledgement_is_not_replayed_without_resynchronization(self):
        from marrow.envs.base import Observation, StepResult

        class Environment:
            env_id = "stateful-test"

            def __init__(self):
                self.steps = 0

            def step_result(self, action):
                self.steps += 1
                return StepResult(
                    Observation(
                        self.env_id, 0, self.steps, action, {}, (), (), {}
                    ),
                    0.0, 0.0, False, False, {},
                )

        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            environment = Environment()
            adapter = EnvironmentActionAdapter(environment)
            executor.register(adapter)
            receipt = executor.execute("env-1", adapter.adapter_id, {"action": "move"})
            result = decode_environment_result(receipt.result)
            self.assertEqual(result.observation.step, 1)
            with self.assertRaises(ActionRecoveryRequired):
                executor.execute("env-1", adapter.adapter_id, {"action": "move"})
            self.assertEqual(environment.steps, 1)

    def test_environment_reset_result_is_persisted_and_acknowledgement_not_replayed(self):
        from marrow.envs.base import Observation

        class Environment:
            env_id = "reset-test"

            def __init__(self):
                self.resets = 0

            def reset(self, seed=None, options=None):
                self.resets += 1
                return Observation(
                    self.env_id, options["variation"], 0, "ready", {}, (), ("move",), {}
                ), {"seed": seed}

        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            environment = Environment()
            adapter = EnvironmentActionAdapter(environment)
            executor.register(adapter)
            request = {
                "operation": "reset",
                "seed": 19,
                "options": {"variation": 3},
            }

            receipt = executor.execute("reset-1", adapter.adapter_id, request)
            observation, info = decode_environment_result(receipt.result)
            self.assertEqual(observation.text, "ready")
            self.assertEqual(observation.variation, 3)
            self.assertEqual(info, {"seed": 19})
            with self.assertRaises(ActionRecoveryRequired):
                executor.execute("reset-1", adapter.adapter_id, request)
            self.assertEqual(environment.resets, 1)

    def test_gymnasium_step_result_round_trips_through_the_action_journal(self):
        class Environment:
            env_id = "gymnasium-test"

            def step(self, action):
                return {"action": action}, 0.25, False, True, {"reason": "limit"}

        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = EnvironmentActionAdapter(Environment())
            executor.register(adapter)
            receipt = executor.execute(
                "gymnasium-step",
                adapter.adapter_id,
                {"action": "move"},
            )

        self.assertEqual(
            decode_environment_result(receipt.result),
            ({"action": "move"}, 0.25, False, True, {"reason": "limit"}),
        )

    def test_malformed_step_result_is_never_recorded_as_acknowledged(self):
        from types import SimpleNamespace

        class Environment:
            env_id = "malformed-result-test"

            def step(self, _action):
                return SimpleNamespace(
                    observation={"untyped": "observation"},
                    reward=1.0,
                    external_score=1.0,
                    terminated=True,
                    truncated=False,
                    info={},
                )

        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = EnvironmentActionAdapter(Environment())
            executor.register(adapter)
            with self.assertRaises(ActionOutcomeUnknown):
                executor.execute(
                    "malformed-step",
                    adapter.adapter_id,
                    {"action": "mutate"},
                )
            self.assertEqual(
                store.get_action_intent("malformed-step")["status"],
                "UNKNOWN",
            )

    def test_environment_reset_unknown_requires_reconciliation_before_retry(self):
        from marrow.envs.base import Observation

        class Environment:
            env_id = "reset-reconcile-test"

            def __init__(self):
                self.resets = 0

            def reset(self, seed=None, options=None):
                self.resets += 1
                if self.resets == 1:
                    raise TimeoutError("reset acknowledgement lost")
                return Observation(self.env_id, 0, 0, "ready", {}, (), (), {}), {}

            def reconcile_reset(self, seed, options, action_id):
                return ActionReconciliation(
                    "not_applied",
                    {"device_query": "reset was not applied", "action_id": action_id},
                )

        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            environment = Environment()
            adapter = EnvironmentActionAdapter(environment)
            executor.register(adapter)
            request = {"operation": "reset", "seed": 7, "options": {}}
            with self.assertRaises(ActionOutcomeUnknown):
                executor.execute("reset-unknown", adapter.adapter_id, request)
            self.assertEqual(store.get_action_intent("reset-unknown")["status"], "UNKNOWN")
            reconciled = executor.reconcile("reset-unknown")
            self.assertEqual(reconciled.status, "RECONCILED_NOT_APPLIED")
            retried = executor.execute("reset-unknown", adapter.adapter_id, request)
            self.assertEqual(retried.status, "ACKNOWLEDGED")
            self.assertEqual(environment.resets, 2)

    def test_thousand_acknowledged_actions_preserve_journal_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            executor.begin_episode("stress-episode", adapter.adapter_id, {"actions": 1000})

            for index in range(1000):
                executor.execute(
                    f"stress-{index}",
                    adapter.adapter_id,
                    {"value": index, "episode_scope_id": "stress-episode"},
                )

            intents = store.list_action_intents(limit=1000)
            self.assertEqual(len(intents), 1000)
            self.assertTrue(all(row["status"] == "ACKNOWLEDGED" for row in intents))
            self.assertTrue(
                all(row["episode_scope_id"] == "stress-episode" for row in intents)
            )
            self.assertEqual(len(adapter.dispatches), 1000)
            self.assertEqual(
                executor.complete_episode("stress-episode", {"actions": 1000})["status"],
                "COMPLETED",
            )
            self.assertTrue(store.integrity_check()["ok"])

    def test_episode_scope_binds_actions_and_blocks_unrelated_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            executor.begin_episode("episode-1", adapter.adapter_id, {"seed": 7})

            executor.execute(
                "episode-1-action",
                adapter.adapter_id,
                {"value": 1, "episode_scope_id": "episode-1"},
            )
            intent = store.get_action_intent("episode-1-action")
            self.assertEqual(intent["episode_scope_id"], "episode-1")
            self.assertEqual(adapter.dispatches[-1].episode_scope_id, "episode-1")
            with self.assertRaisesRegex(RuntimeError, "episode scope"):
                executor.execute("unrelated-action", adapter.adapter_id, {"value": 2})

            completed = executor.complete_episode("episode-1", {"steps": 1})
            self.assertEqual(completed["status"], "COMPLETED")
            self.assertEqual(
                [event["to_status"] for event in store.episode_scope_event_history("episode-1")],
                ["OPEN", "COMPLETED"],
            )
            self.assertEqual(
                executor.execute(
                    "unrelated-action", adapter.adapter_id, {"value": 2}
                ).status,
                "ACKNOWLEDGED",
            )

    def test_incomplete_scope_requires_evidence_to_abandon(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            executor.begin_episode("episode-open", adapter.adapter_id)
            self.assertEqual(
                [scope["scope_id"] for scope in executor.pending_episode_scopes()],
                ["episode-open"],
            )
            with self.assertRaisesRegex(RuntimeError, "already exists"):
                executor.begin_episode("episode-open", adapter.adapter_id)
            with self.assertRaisesRegex(RuntimeError, "must be completed"):
                executor.begin_episode("episode-next", adapter.adapter_id)
            with self.assertRaisesRegex(ValueError, "evidence"):
                executor.abandon_episode("episode-open", reconciler="operator", evidence={})
            with self.assertRaisesRegex(PermissionError, "trusted authorizer"):
                executor.abandon_episode(
                    "episode-open",
                    reconciler="operator-1",
                    evidence={"environment_reset": "manually confirmed"},
                )
            self.assertEqual(
                store.get_episode_scope("episode-open")["status"],
                "OPEN",
            )

            denied_authorizer = _TestReconciliationAuthorizer(allowed=False)
            denied_executor = ActionExecutor(
                store, reconciliation_authorizer=denied_authorizer
            )
            denied_executor.register(adapter)
            with self.assertRaisesRegex(PermissionError, "denied"):
                denied_executor.abandon_episode(
                    "episode-open",
                    reconciler="operator-1",
                    evidence={"environment_reset": "manually confirmed"},
                )
            self.assertEqual(
                store.get_episode_scope("episode-open")["status"],
                "OPEN",
            )

            authorizer = _TestReconciliationAuthorizer(allowed=True)
            trusted_executor = ActionExecutor(
                store, reconciliation_authorizer=authorizer
            )
            trusted_executor.register(adapter)
            abandoned = trusted_executor.abandon_episode(
                "episode-open",
                reconciler="operator-1",
                evidence={"environment_reset": "manually confirmed"},
            )
            self.assertEqual(abandoned["status"], "ABANDONED")
            self.assertEqual(trusted_executor.pending_episode_scopes(), [])
            self.assertEqual(authorizer.calls[0][0], "episode")
            self.assertEqual(
                executor.begin_episode("episode-next", adapter.adapter_id)["status"],
                "OPEN",
            )

    def test_open_episode_scope_survives_cold_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "actions.db"
            adapter = _Adapter()
            with open_store(db_path) as store:
                executor = ActionExecutor(store)
                executor.register(adapter)
                executor.begin_episode("interrupted-episode", adapter.adapter_id, {"seed": 3})

            with open_store(db_path) as store:
                executor = ActionExecutor(store)
                executor.register(_Adapter())
                pending = executor.pending_episode_scopes()
                self.assertEqual(
                    [scope["scope_id"] for scope in pending],
                    ["interrupted-episode"],
                )
                with self.assertRaisesRegex(RuntimeError, "must be completed"):
                    executor.begin_episode("next-episode", adapter.adapter_id)

    def test_episode_cannot_complete_while_action_outcome_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            executor.begin_episode("episode-unknown", adapter.adapter_id, {"seed": 9})
            adapter.dispatch = lambda _request: (_ for _ in ()).throw(TimeoutError("lost"))
            with self.assertRaises(ActionOutcomeUnknown):
                executor.execute(
                    "unknown-in-episode",
                    adapter.adapter_id,
                    {"value": 9, "episode_scope_id": "episode-unknown"},
                )
            with self.assertRaisesRegex(RuntimeError, "unresolved action"):
                executor.complete_episode("episode-unknown", {"steps": 1})

            adapter.resolution = "not_applied"
            executor.reconcile("unknown-in-episode")
            adapter.dispatch = _Adapter.dispatch.__get__(adapter, _Adapter)
            executor.execute(
                "unknown-in-episode",
                adapter.adapter_id,
                {"value": 9, "episode_scope_id": "episode-unknown"},
            )
            self.assertEqual(
                executor.complete_episode("episode-unknown", {"steps": 1})["status"],
                "COMPLETED",
            )

    def test_episode_cannot_complete_with_a_prepared_intent(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            executor.begin_episode("episode-prepared", adapter.adapter_id)
            payload_json = '{"episode_scope_id":"episode-prepared"}'
            store.create_action_intent(
                action_id="prepared-in-episode",
                adapter_id=adapter.adapter_id,
                payload_digest=hashlib.sha256(payload_json.encode("utf-8")).hexdigest(),
                payload_json=payload_json,
                effect_guarantee="irreversible",
                episode_scope_id="episode-prepared",
            )

            with self.assertRaisesRegex(RuntimeError, "unresolved action"):
                executor.complete_episode("episode-prepared", {"steps": 0})

    def test_reusing_action_id_for_different_request_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, open_store(Path(tmp) / "actions.db") as store:
            executor = ActionExecutor(store)
            adapter = _Adapter()
            executor.register(adapter)
            executor.execute("a-4", adapter.adapter_id, {"value": 1})
            with self.assertRaisesRegex(ValueError, "reused"):
                executor.execute("a-4", adapter.adapter_id, {"value": 2})

    def test_process_exit_during_dispatch_recovers_as_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "actions.db"
            script = """
import os
import sys
from marrow.memory.sqlite_store import open_store

store = open_store(sys.argv[1])
store.create_action_intent("crash-action", "test.adapter", "digest", "{}", "irreversible")
store.transition_action_intent("crash-action", "PREPARED", "DISPATCHING")
os._exit(23)
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", script, str(db_path)],
                cwd=Path(__file__).resolve().parents[2],
                capture_output=True,
                check=False,
                timeout=20,
            )
            self.assertEqual(result.returncode, 23, result.stderr.decode(errors="replace"))
            with open_store(db_path) as store:
                executor = ActionExecutor(store)
                self.assertEqual(executor.recover_incomplete(), ["crash-action"])
                self.assertEqual(
                    store.get_action_intent("crash-action")["status"], "UNKNOWN"
                )
                self.assertEqual(
                    [item["action_id"] for item in executor.pending_reconciliation()],
                    ["crash-action"],
                )

    def test_tool_bus_action_journal_survives_kernel_state_rollback(self):
        from marrow.embodiment.tools import EmbodimentToolBus
        from marrow.runtime.kernel import RuntimeKernel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kernel = RuntimeKernel(root / "data", root / "sandbox")
            bus = EmbodimentToolBus(
                root / "sandbox",
                root / "data",
                kernel=kernel,
                allowed_capabilities=("robotics",),
            )
            calls = []
            bus.robot_bus.trigger_estop = lambda reason: calls.append(reason) or {
                "estopped": True,
                "reason": reason,
            }
            original_step = kernel.step_transaction

            def fail_state_commit(state, _work_fn, name="tick"):
                def fail(_cur_state, _ctx):
                    raise RuntimeError("injected state failure")
                return original_step(state, fail, name=name)

            kernel.step_transaction = fail_state_commit
            with self.assertRaisesRegex(RuntimeError, "was acknowledged"):
                bus.call(
                    "robotics.estop",
                    {"reason": "test"},
                    state=kernel.load_or_init_state(),
                    action_id="tool-action-1",
                )
            intent = kernel.action_store.get_action_intent("tool-action-1")
            self.assertEqual(intent["status"], "ACKNOWLEDGED")
            self.assertEqual(len(calls), 1)

            kernel.step_transaction = original_step
            duplicate = bus.call("robotics.estop", {"reason": "test"}, action_id="tool-action-1")
            self.assertEqual(duplicate["result"]["estopped"], True)
            self.assertEqual(len(calls), 1)
            bus.close()
            kernel.close()


if __name__ == "__main__":
    unittest.main()
