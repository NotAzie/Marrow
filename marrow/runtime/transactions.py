"""Coordinated atomic cross-store 2PC transaction manager across State, SQLite WAL, and Sandbox checkpoints. Contract: contracts/runtime/transactions.md"""

import contextlib
import json
import os
from pathlib import Path

from marrow.hands import checkpoint, rollback
from marrow.runtime.versioning import state_digest
from marrow.storage import atomic_write_text, fsync_directory, mkdir_durable

_INTENT_FILE = "txn_intent.json"


@contextlib.contextmanager
def _root_env(data_root, sandbox_root):
    old_d = os.environ.get("MARROW_DATA")
    old_s = os.environ.get("MARROW_SANDBOX")
    os.environ["MARROW_DATA"] = str(data_root)
    os.environ["MARROW_SANDBOX"] = str(sandbox_root)
    try:
        yield
    finally:
        if old_d is None:
            os.environ.pop("MARROW_DATA", None)
        else:
            os.environ["MARROW_DATA"] = old_d
        if old_s is None:
            os.environ.pop("MARROW_SANDBOX", None)
        else:
            os.environ["MARROW_SANDBOX"] = old_s


class TransactionCoordinator:
    """Two-phase commit + durable write-ahead intent + failpoint simulator preventing SQLite/Sandbox split-brain."""

    def __init__(self, data_root, sandbox_root, store=None, failpoint_fn=None):
        self.data_root = Path(data_root)
        self.sandbox_root = Path(sandbox_root)
        self.store = store
        self.failpoint_fn = failpoint_fn
        self._intent_path = self.data_root / _INTENT_FILE
        self._seq = 0

    def _hit(self, stage):
        if self.failpoint_fn is not None:
            self.failpoint_fn(stage)

    def begin(self, state):
        """Prepare atomic snapshots on BOTH filesystem/sandbox (`cp-N`) and SQLite (`dbcp-N`)."""
        if self._intent_path.is_file():
            raise RuntimeError("incomplete transaction intent exists; run recover() first")
        mkdir_durable(self.data_root)
        mkdir_durable(self.sandbox_root)
        self._seq += 1
        txn_id = f"txn-{self._seq}-{state_digest(state)[:10]}"

        with _root_env(self.data_root, self.sandbox_root):
            cp_id = checkpoint.save(state)
            self._hit("after_cp_save")
            checkpoint.protect(cp_id)
            self._hit("after_cp_protect")

        dbcp_id = self.store.snapshot() if self.store is not None else None
        self._hit("after_db_snapshot")
        intent = {
            "txn_id": txn_id,
            "phase": "prepared",
            "cp_id": cp_id,
            "dbcp_id": dbcp_id,
            "pre_digest": state_digest(state),
        }
        atomic_write_text(self._intent_path, json.dumps(intent, sort_keys=True, allow_nan=False))
        self._hit("after_intent_prepared")
        return intent

    def commit(self, intent, post_state, state_writer=None):
        """Persist `post_state` under prepared guard, then finalize commit and clear intent."""
        if not isinstance(intent, dict) or "cp_id" not in intent:
            raise ValueError("invalid transaction intent")
        if state_writer is not None:
            state_writer(post_state)
        self._hit("after_state_write")
        committed = dict(intent)
        committed["phase"] = "committed"
        committed["post_digest"] = state_digest(post_state)
        atomic_write_text(self._intent_path, json.dumps(committed, sort_keys=True, allow_nan=False))
        self._hit("after_intent_committed")
        with _root_env(self.data_root, self.sandbox_root):
            if checkpoint.protected() == intent["cp_id"]:
                checkpoint.unprotect(intent["cp_id"])
        self._hit("after_unprotect")
        self._intent_path.unlink(missing_ok=True)
        fsync_directory(self.data_root)
        return committed

    def abort(self, intent):
        """Roll back BOTH SQLite (`dbcp-N`) and filesystem/sandbox (`cp-N`), clearing intent cleanly."""
        if not isinstance(intent, dict) or "cp_id" not in intent:
            raise ValueError("invalid transaction intent")
        if self.store is not None and intent.get("dbcp_id"):
            self.store.restore(intent["dbcp_id"])
        with _root_env(self.data_root, self.sandbox_root):
            restored = rollback.undo(intent["cp_id"])
        self._intent_path.unlink(missing_ok=True)
        fsync_directory(self.data_root)
        return restored

    def recover(self, state_writer=None):
        """Recover cleanly from an interrupted `txn_intent.json` after process crash."""
        if not self._intent_path.is_file():
            with _root_env(self.data_root, self.sandbox_root):
                prot = checkpoint.protected()
                if prot is not None:
                    restored = rollback.undo(prot)
                    return {"status": "recovered_protected", "checkpoint_id": prot, "state": restored}
            return {"status": "clean", "checkpoint_id": None, "state": None}

        intent = json.loads(self._intent_path.read_text(encoding="utf-8"))
        phase = intent.get("phase")
        if phase == "prepared":
            restored = self.abort(intent)
            if state_writer is not None:
                state_writer(restored)
            return {"status": "aborted_prepared", "txn_id": intent["txn_id"], "state": restored}
        if phase == "committed":
            with _root_env(self.data_root, self.sandbox_root):
                if checkpoint.protected() == intent.get("cp_id"):
                    checkpoint.unprotect(intent["cp_id"])
            self._intent_path.unlink(missing_ok=True)
            fsync_directory(self.data_root)
            return {"status": "finalized_committed", "txn_id": intent["txn_id"], "state": None}
        raise ValueError(f"corrupt transaction intent phase: {phase!r}")
