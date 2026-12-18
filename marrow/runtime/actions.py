"""Durable action intents and conservative recovery for external effects."""

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


_EFFECT_GUARANTEES = frozenset({"irreversible", "idempotent", "compensatable"})
_RECONCILIATION_TARGETS = {
    "applied": "RECONCILED_APPLIED",
    "not_applied": "RECONCILED_NOT_APPLIED",
    "partial": "RECONCILED_PARTIAL",
    "indeterminate": "RECONCILED_INDETERMINATE",
}


def action_journal_path(data_root):
    """Return a durable journal path outside roots restored by sandbox checkpoints."""
    root = Path(data_root).resolve()
    return root.parent / f"{root.name}.actions" / "action_journal.db"


class ActionOutcomeUnknown(RuntimeError):
    """Raised when an external action may have occurred but is not acknowledged."""

    def __init__(self, action_id, message, checkpoint_id=None):
        super().__init__(f"action outcome is UNKNOWN for {action_id!r}: {message}")
        self.action_id = action_id
        self.checkpoint_id = checkpoint_id


class ActionInProgress(RuntimeError):
    """Raised when another caller already owns an action's dispatch boundary."""

    def __init__(self, action_id):
        super().__init__(f"action {action_id!r} is already dispatching")
        self.action_id = action_id


class ActionRecoveryRequired(RuntimeError):
    """Raised when an acknowledged action cannot be safely resumed in this adapter."""

    def __init__(self, action_id):
        super().__init__(
            f"action {action_id!r} is acknowledged; adapter recovery is required "
            "before the result can be replayed"
        )
        self.action_id = action_id


@dataclass(frozen=True)
class ActionRequest:
    action_id: str
    adapter_id: str
    payload: dict
    idempotency_key: str | None
    attempt: int
    effect_guarantee: str
    guarantee_evidence: dict
    episode_scope_id: str | None = None


@dataclass(frozen=True)
class ActionReceipt:
    action_id: str
    status: str
    result: object


@dataclass(frozen=True)
class ActionReconciliation:
    resolution: str
    evidence: dict
    result: object = None


class ActionAdapter(Protocol):
    adapter_id: str
    effect_guarantee: str

    def dispatch(self, request: ActionRequest): ...

    def reconcile(self, request: ActionRequest) -> ActionReconciliation: ...


class ReconciliationAuthorizer(Protocol):
    def authorize_action_reconciliation(
        self, *, action_id, adapter_id, resolution, reconciler, evidence, result
    ) -> bool: ...

    def authorize_episode_abandonment(
        self, *, scope_id, adapter_id, reconciler, evidence
    ) -> bool: ...


class EnvironmentActionAdapter:
    """Adapt environment stepping to the shared durable action interface."""

    effect_guarantee = "irreversible"
    requires_reconciliation_for_acknowledged = True

    def __init__(self, environment):
        self.environment = environment
        env_id = getattr(environment, "env_id", type(environment).__name__)
        env_type = f"{type(environment).__module__}.{type(environment).__qualname__}"
        self.adapter_id = f"environment:{env_id}:{env_type}"
        declared = getattr(environment, "action_effect_guarantee", "irreversible")
        if declared not in _EFFECT_GUARANTEES:
            raise ValueError(f"unsupported environment effect guarantee {declared!r}")
        self.effect_guarantee = declared
        self.guarantee_evidence = getattr(
            environment, "action_guarantee_evidence", {}
        )

    def dispatch(self, request):
        operation = request.payload.get("operation", "step")
        if operation == "reset":
            reset_result = self.environment.reset(
                seed=request.payload.get("seed"),
                options=request.payload.get("options"),
            )
            if isinstance(reset_result, tuple) and len(reset_result) == 2:
                observation, info = reset_result
            else:
                observation, info = reset_result, {}
            return {
                "kind": "reset_result",
                "observation": _serialize_observation(observation, self.environment),
                "info": _json_compatible(info),
            }
        if operation != "step":
            raise ValueError(f"unsupported environment operation {operation!r}")
        action = request.payload["action"]
        if callable(getattr(self.environment, "step_result", None)):
            result = self.environment.step_result(action)
        else:
            result = self.environment.step(action)
        if hasattr(result, "observation") and hasattr(result, "reward"):
            observation = result.observation
            serialized_observation = _serialize_observation(
                observation, self.environment
            )
            if serialized_observation["kind"] != "consequential":
                raise TypeError(
                    "StepResult observation must expose the ConsequentialEnv observation fields"
                )
            return {
                "kind": "step_result",
                "observation": serialized_observation["value"],
                "reward": _json_compatible(result.reward),
                "external_score": _json_compatible(result.external_score),
                "terminated": _json_compatible(result.terminated),
                "truncated": _json_compatible(result.truncated),
                "info": _json_compatible(result.info),
            }
        if isinstance(result, tuple) and len(result) == 5:
            observation, reward, terminated, truncated, info = result
            return {
                "kind": "gymnasium_step",
                "observation": _json_compatible(observation),
                "reward": _json_compatible(reward),
                "terminated": _json_compatible(terminated),
                "truncated": _json_compatible(truncated),
                "info": _json_compatible(info),
            }
        raise TypeError("environment action must return StepResult or a Gymnasium 5-tuple")

    def reconcile(self, request):
        reconcile_fn = getattr(self.environment, "reconcile_action", None)
        operation = request.payload.get("operation", "step")
        if operation == "reset":
            reconcile_reset_fn = getattr(self.environment, "reconcile_reset", None)
            if not callable(reconcile_reset_fn):
                raise RuntimeError(
                    f"environment adapter {self.adapter_id!r} cannot reconcile resets"
                )
            outcome = reconcile_reset_fn(
                request.payload.get("seed"),
                request.payload.get("options"),
                request.action_id,
            )
        else:
            if not callable(reconcile_fn):
                raise RuntimeError(
                    f"environment adapter {self.adapter_id!r} cannot reconcile actions"
                )
            outcome = reconcile_fn(request.payload["action"], request.action_id)
        if not isinstance(outcome, ActionReconciliation):
            raise TypeError("environment reconcile_action must return ActionReconciliation")
        return outcome


def _json_compatible(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_compatible(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_compatible(tolist())
    raise TypeError(f"environment result contains unsupported value {type(value).__name__}")


def _serialize_observation(observation, environment):
    if any(hasattr(observation, key) for key in ("env_id", "text", "legal_actions")):
        return {
            "kind": "consequential",
            "value": {
                "env_id": getattr(
                    observation,
                    "env_id",
                    getattr(environment, "env_id", type(environment).__name__),
                ),
                "variation": getattr(observation, "variation", 0),
                "step": getattr(observation, "step", 0),
                "text": getattr(observation, "text", ""),
                "entities": _json_compatible(getattr(observation, "entities", {})),
                "predicates": _json_compatible(getattr(observation, "predicates", ())),
                "legal_actions": _json_compatible(getattr(observation, "legal_actions", ())),
                "metadata": _json_compatible(getattr(observation, "metadata", {})),
            },
        }
    return {"kind": "raw", "value": _json_compatible(observation)}


def _deserialize_observation(serialized):
    if serialized["kind"] == "raw":
        return serialized["value"]
    if serialized["kind"] == "consequential":
        from marrow.envs.base import Observation

        value = serialized["value"]
        return Observation(
            env_id=value["env_id"],
            variation=value["variation"],
            step=value["step"],
            text=value["text"],
            entities=value["entities"],
            predicates=tuple(value["predicates"]),
            legal_actions=tuple(value["legal_actions"]),
            metadata=value["metadata"],
        )
    raise ValueError(f"unsupported persisted observation kind {serialized['kind']!r}")


def decode_environment_result(value):
    """Rebuild the environment result structure stored in an action receipt."""
    if value.get("kind") == "reset_result":
        return _deserialize_observation(value["observation"]), value["info"]
    if value.get("kind") == "step_result":
        from marrow.envs.base import Observation, StepResult

        observation = value["observation"]
        return StepResult(
            observation=_deserialize_observation({
                "kind": "consequential",
                "value": observation,
            }),
            reward=value["reward"],
            external_score=value["external_score"],
            terminated=value["terminated"],
            truncated=value["truncated"],
            info=value["info"],
        )
    if value.get("kind") == "gymnasium_step":
        return (
            value["observation"],
            value["reward"],
            value["terminated"],
            value["truncated"],
            value["info"],
        )
    raise ValueError(f"unsupported persisted environment result kind {value.get('kind')!r}")


class ActionExecutor:
    """The durable boundary through which adapters dispatch consequential actions."""

    def __init__(
        self,
        store,
        reconciliation_authorizer: ReconciliationAuthorizer | None = None,
    ):
        self.store = store
        self.reconciliation_authorizer = reconciliation_authorizer
        self._adapters = {}
        self._seq_lock = threading.Lock()
        self._scope_seq = 0
        self._action_seq = 0

    def next_scope_id(self, prefix="scope"):
        """Return deterministic monotonically increasing scope id."""
        with self._seq_lock:
            existing = len(self.store.list_episode_scopes(limit=1_000_000))
            self._scope_seq = max(self._scope_seq, existing) + 1
            return f"{prefix}:{self._scope_seq:08d}"

    def next_action_id(self, prefix="act"):
        """Return deterministic monotonically increasing action id."""
        with self._seq_lock:
            existing = len(self.store.list_action_intents(limit=1_000_000))
            self._action_seq = max(self._action_seq, existing) + 1
            return f"{prefix}:{self._action_seq:08d}"

    def register(self, adapter):
        adapter_id = getattr(adapter, "adapter_id", None)
        guarantee = getattr(adapter, "effect_guarantee", "irreversible")
        if not isinstance(adapter_id, str) or not adapter_id.strip():
            raise ValueError("adapter_id must be a non-empty string")
        if guarantee not in _EFFECT_GUARANTEES:
            raise ValueError(f"unsupported effect guarantee {guarantee!r}")
        evidence = getattr(adapter, "guarantee_evidence", {})
        if guarantee != "irreversible" and (
            not isinstance(evidence, dict) or not evidence
        ):
            raise ValueError(
                f"adapter {adapter_id!r} must provide evidence for {guarantee!r}"
            )
        evidence_json = json.dumps(
            evidence, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if not callable(getattr(adapter, "dispatch", None)):
            raise TypeError("action adapter must implement dispatch(request)")
        existing = self._adapters.get(adapter_id)
        if existing is not None and (
            type(existing) is not type(adapter)
            or getattr(existing, "effect_guarantee", "irreversible") != guarantee
            or getattr(existing, "guarantee_evidence", {}) != evidence
        ):
            raise ValueError(f"adapter {adapter_id!r} is already registered incompatibly")
        self._adapters[adapter_id] = adapter

    def execute(self, action_id, adapter_id, payload, idempotency_key=None):
        if not isinstance(action_id, str) or not action_id.strip():
            raise ValueError("action_id must be a non-empty string")
        if not isinstance(payload, dict):
            raise TypeError("action payload must be a dict")
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str) or not idempotency_key
        ):
            raise ValueError("idempotency_key must be None or a non-empty string")
        episode_scope_id = payload.get("episode_scope_id")
        if episode_scope_id is not None and (
            not isinstance(episode_scope_id, str) or not episode_scope_id.strip()
        ):
            raise ValueError("episode_scope_id must be None or a non-empty string")
        adapter = self._adapter(adapter_id)
        payload_json = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        payload_digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        intent = self.store.create_action_intent(
            action_id=action_id,
            adapter_id=adapter_id,
            payload_digest=payload_digest,
            payload_json=payload_json,
            effect_guarantee=getattr(adapter, "effect_guarantee", "irreversible"),
            guarantee_evidence_json=json.dumps(
                getattr(adapter, "guarantee_evidence", {}),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ),
            idempotency_key=idempotency_key,
            episode_scope_id=episode_scope_id,
        )

        if intent["status"] == "ACKNOWLEDGED" and getattr(
            adapter, "requires_reconciliation_for_acknowledged", False
        ):
            raise ActionRecoveryRequired(action_id)
        if intent["status"] in ("ACKNOWLEDGED", "RECONCILED_APPLIED"):
            return self._receipt(intent)
        if intent["status"] == "DISPATCHING":
            raise ActionInProgress(action_id)
        if intent["status"] == "UNKNOWN":
            raise ActionOutcomeUnknown(action_id, "reconciliation is required before replay")
        if intent["status"] not in ("PREPARED", "RECONCILED_NOT_APPLIED"):
            raise RuntimeError(
                f"action {action_id!r} cannot dispatch from state {intent['status']!r}"
            )

        try:
            intent = self.store.transition_action_intent(
                action_id, intent["status"], "DISPATCHING"
            )
        except RuntimeError:
            current = self.store.get_action_intent(action_id)
            if current is None:
                raise
            if current["status"] == "DISPATCHING":
                raise ActionInProgress(action_id) from None
            if current["status"] == "ACKNOWLEDGED" and getattr(
                adapter, "requires_reconciliation_for_acknowledged", False
            ):
                raise ActionRecoveryRequired(action_id) from None
            if current["status"] in ("ACKNOWLEDGED", "RECONCILED_APPLIED"):
                return self._receipt(current)
            if current["status"] == "UNKNOWN":
                raise ActionOutcomeUnknown(
                    action_id, "concurrent dispatch left the outcome unresolved"
                ) from None
            raise
        request = self._request(intent)
        try:
            result = adapter.dispatch(request)
        except Exception as exc:
            self.store.transition_action_intent(
                action_id, "DISPATCHING", "UNKNOWN",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise ActionOutcomeUnknown(action_id, str(exc)) from exc

        try:
            result_json = json.dumps(
                result, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            intent = self.store.transition_action_intent(
                action_id,
                "DISPATCHING",
                "ACKNOWLEDGED",
                result_json=result_json,
            )
        except Exception as exc:
            current = self.store.get_action_intent(action_id)
            if current is not None and current["status"] == "DISPATCHING":
                self.store.transition_action_intent(
                    action_id, "DISPATCHING", "UNKNOWN",
                    error=f"acknowledgement persistence failed: {type(exc).__name__}: {exc}",
                )
            raise ActionOutcomeUnknown(
                action_id, f"effect returned but acknowledgement was not durable: {exc}"
            ) from exc
        return self._receipt(intent)

    def begin_episode(self, scope_id, adapter_id, metadata=None):
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ValueError("scope_id must be a non-empty string")
        adapter = self._adapter(adapter_id)
        metadata = {} if metadata is None else metadata
        if not isinstance(metadata, dict):
            raise TypeError("episode metadata must be a dict")
        metadata_json = json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return self.store.begin_episode_scope(
            scope_id, adapter.adapter_id, metadata_json
        )

    def complete_episode(self, scope_id, result):
        if not isinstance(result, dict):
            raise TypeError("episode result must be a dict")
        result_json = json.dumps(
            result, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return self.store.complete_episode_scope(scope_id, result_json)

    def pending_episode_scopes(self):
        return self.store.list_episode_scopes(statuses=("OPEN",))

    def lifecycle_status(self):
        action_fields = ("action_id", "adapter_id", "status", "attempts", "updated_at")
        scope_fields = ("scope_id", "adapter_id", "status", "created_at", "updated_at")
        return {
            "unresolved_actions": [
                {key: action[key] for key in action_fields}
                for action in self.pending_reconciliation()
            ],
            "open_episode_scopes": [
                {key: scope[key] for key in scope_fields}
                for scope in self.pending_episode_scopes()
            ],
        }

    def abandon_episode(self, scope_id, *, reconciler, evidence):
        if not isinstance(reconciler, str) or not reconciler.strip():
            raise ValueError("reconciler must be a non-empty identifier")
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("episode abandonment requires non-empty evidence")
        scope = self.store.get_episode_scope(scope_id)
        if scope is None:
            raise KeyError(f"unknown episode scope {scope_id!r}")
        if scope["status"] != "OPEN":
            raise RuntimeError(
                f"episode scope {scope_id!r} cannot be abandoned from {scope['status']!r}"
            )
        resolution_json = json.dumps(
            {"reconciler": reconciler, "evidence": evidence},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self._authorize_manual(
            "authorize_episode_abandonment",
            scope_id=scope_id,
            adapter_id=scope["adapter_id"],
            reconciler=reconciler,
            evidence=json.loads(json.dumps(
                evidence, sort_keys=True, separators=(",", ":"), allow_nan=False
            )),
        )
        return self.store.abandon_episode_scope(scope_id, resolution_json)

    def reconcile(self, action_id):
        intent = self.store.get_action_intent(action_id)
        if intent is None:
            raise KeyError(f"unknown action_id {action_id!r}")
        reconcilable = {
            "UNKNOWN",
            "ACKNOWLEDGED",
            "RECONCILED_PARTIAL",
            "RECONCILED_INDETERMINATE",
        }
        if intent["status"] not in reconcilable:
            raise RuntimeError(
                f"action {action_id!r} cannot be reconciled from {intent['status']!r}"
            )
        adapter = self._adapter(intent["adapter_id"])
        reconcile_fn = getattr(adapter, "reconcile", None)
        if not callable(reconcile_fn):
            raise RuntimeError(f"adapter {intent['adapter_id']!r} cannot reconcile actions")
        outcome = reconcile_fn(self._request(intent))
        if not isinstance(outcome, ActionReconciliation):
            raise TypeError("reconcile(request) must return ActionReconciliation")
        if not isinstance(outcome.evidence, dict) or not outcome.evidence:
            raise ValueError("reconciliation evidence must be a non-empty object")
        target = _RECONCILIATION_TARGETS.get(outcome.resolution)
        if target is None:
            raise ValueError(f"invalid reconciliation resolution {outcome.resolution!r}")
        evidence_json = json.dumps(
            {"evidence": outcome.evidence, "result": outcome.result},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        result_json = (
            json.dumps(outcome.result, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if outcome.resolution == "applied" else None
        )
        updated = self.store.transition_action_intent(
            action_id,
            intent["status"],
            target,
            result_json=result_json,
            resolution_json=evidence_json,
        )
        return self._receipt(updated)

    def record_reconciliation(
        self, action_id, resolution, *, reconciler, evidence, result=None
    ):
        """Record manual reconciliation only after the configured authority approves it."""
        intent = self.store.get_action_intent(action_id)
        if intent is None:
            raise KeyError(f"unknown action_id {action_id!r}")
        allowed_from = {
            "UNKNOWN",
            "ACKNOWLEDGED",
            "RECONCILED_PARTIAL",
            "RECONCILED_INDETERMINATE",
        }
        if intent["status"] not in allowed_from:
            raise RuntimeError(
                f"action {action_id!r} cannot be reconciled from {intent['status']!r}"
            )
        if not isinstance(reconciler, str) or not reconciler.strip():
            raise ValueError("reconciler must be a non-empty identifier")
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("reconciliation evidence must be a non-empty object")
        target = _RECONCILIATION_TARGETS.get(resolution)
        if target is None:
            raise ValueError(f"invalid reconciliation resolution {resolution!r}")
        evidence_json = json.dumps(
            evidence, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        result_evidence_json = json.dumps(
            result, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        resolution_json = json.dumps(
            {
                "reconciler": reconciler,
                "evidence": json.loads(evidence_json),
                "result": json.loads(result_evidence_json),
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        result_json = (
            result_evidence_json if resolution == "applied" else None
        )
        self._authorize_manual(
            "authorize_action_reconciliation",
            action_id=action_id,
            adapter_id=intent["adapter_id"],
            resolution=resolution,
            reconciler=reconciler,
            evidence=json.loads(evidence_json),
            result=json.loads(result_evidence_json),
        )
        updated = self.store.transition_action_intent(
            action_id,
            intent["status"],
            target,
            result_json=result_json,
            resolution_json=resolution_json,
        )
        return self._receipt(updated)

    def _authorize_manual(self, method_name, **details):
        if self.reconciliation_authorizer is None:
            raise PermissionError(
                "manual reconciliation is disabled without a trusted authorizer"
            )
        authorize = getattr(self.reconciliation_authorizer, method_name, None)
        if not callable(authorize):
            raise TypeError(
                f"reconciliation authorizer must implement {method_name}(...)"
            )
        if authorize(**details) is not True:
            raise PermissionError("reconciliation authorizer denied the operation")

    def recover_incomplete(self):
        """Conservatively classify persisted dispatches without acknowledgements."""
        recovered = []
        for intent in self.store.list_action_intents(statuses=("DISPATCHING",)):
            try:
                updated = self.store.transition_action_intent(
                    intent["action_id"],
                    "DISPATCHING",
                    "UNKNOWN",
                    error="recovery found no durable acknowledgement",
                )
                recovered.append(updated["action_id"])
            except RuntimeError:
                current = self.store.get_action_intent(intent["action_id"])
                if current is None or current["status"] not in (
                    "ACKNOWLEDGED", "UNKNOWN"
                ):
                    raise
        return recovered

    def pending_reconciliation(self):
        return self.store.list_action_intents(
            statuses=(
                "DISPATCHING",
                "UNKNOWN",
                "RECONCILED_PARTIAL",
                "RECONCILED_INDETERMINATE",
            )
        )

    def _adapter(self, adapter_id):
        if not isinstance(adapter_id, str) or not adapter_id.strip():
            raise ValueError("adapter_id must be a non-empty string")
        try:
            return self._adapters[adapter_id]
        except KeyError as exc:
            raise KeyError(f"unregistered action adapter {adapter_id!r}") from exc

    @staticmethod
    def _request(intent):
        return ActionRequest(
            action_id=intent["action_id"],
            adapter_id=intent["adapter_id"],
            payload=json.loads(intent["payload_json"]),
            idempotency_key=intent["idempotency_key"],
            attempt=intent["attempts"],
            effect_guarantee=intent["effect_guarantee"],
            guarantee_evidence=json.loads(intent["guarantee_evidence_json"]),
            episode_scope_id=intent["episode_scope_id"],
        )

    @staticmethod
    def _receipt(intent):
        result = json.loads(intent["result_json"]) if intent["result_json"] else None
        return ActionReceipt(
            action_id=intent["action_id"],
            status=intent["status"],
            result=result,
        )
