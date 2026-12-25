"""Transactional SQLite WAL + FTS5 cognitive store. Contract: contracts/memory/sqlite_store.md"""

import contextlib
import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path

from marrow.storage import mkdir_durable

_FTS_TOKEN = re.compile(r"[a-z0-9_]+")
_MAX_DB_CHECKPOINTS = 32
DB_SCHEMA_VERSION = 4

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    tick INTEGER NOT NULL,
    env_id TEXT NOT NULL,
    variation INTEGER NOT NULL,
    action TEXT NOT NULL,
    action_schema TEXT NOT NULL,
    pre_state_json TEXT NOT NULL,
    post_state_json TEXT NOT NULL,
    outcome_json TEXT NOT NULL,
    is_intervention INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_env_action ON episodes(env_id, action_schema);
CREATE INDEX IF NOT EXISTS idx_episodes_session_tick ON episodes(session_id, tick);

CREATE TABLE IF NOT EXISTS episode_experiences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    planner_mode TEXT NOT NULL,
    episode_id TEXT NOT NULL,
    env_id TEXT NOT NULL,
    variation INTEGER NOT NULL,
    final_tick INTEGER NOT NULL,
    solved INTEGER NOT NULL,
    oracle_json TEXT NOT NULL,
    trajectory_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE(planner_mode, episode_id)
);
CREATE INDEX IF NOT EXISTS idx_experiences_session_id ON episode_experiences(session_id, id);
CREATE INDEX IF NOT EXISTS idx_experiences_mode_id ON episode_experiences(planner_mode, id);

CREATE TABLE IF NOT EXISTS hypotheses (
    id TEXT PRIMARY KEY,
    domain_tag TEXT NOT NULL DEFAULT 'stateless',
    scope_json TEXT NOT NULL,
    action_schema TEXT NOT NULL,
    counts_json TEXT NOT NULL,
    n_obs INTEGER NOT NULL,
    n_int INTEGER NOT NULL,
    n_eff REAL NOT NULL,
    preq_nll REAL NOT NULL,
    preq_brier REAL NOT NULL,
    updated_tick INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hypotheses_action ON hypotheses(action_schema);

CREATE TABLE IF NOT EXISTS beliefs (
    id TEXT PRIMARY KEY,
    proposition TEXT NOT NULL,
    source_id TEXT NOT NULL,
    prior_alpha REAL NOT NULL,
    prior_beta REAL NOT NULL,
    post_alpha REAL NOT NULL,
    post_beta REAL NOT NULL,
    verified_count INTEGER NOT NULL,
    status TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS beliefs_fts USING fts5(
    id UNINDEXED,
    proposition,
    source_id
);

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    alpha REAL NOT NULL,
    beta REAL NOT NULL,
    claims_total INTEGER NOT NULL,
    claims_verified INTEGER NOT NULL,
    claims_falsified INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS skills (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    preconditions_json TEXT NOT NULL,
    steps_json TEXT NOT NULL,
    effects_json TEXT NOT NULL,
    attempts INTEGER NOT NULL,
    successes INTEGER NOT NULL,
    preq_success_rate REAL NOT NULL,
    mdl_gain REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS causal_edges (
    cause TEXT NOT NULL,
    effect TEXT NOT NULL,
    status TEXT NOT NULL,
    ate REAL,
    obs_support INTEGER NOT NULL,
    int_support INTEGER NOT NULL,
    confounder_note TEXT NOT NULL,
    PRIMARY KEY (cause, effect)
);

CREATE TABLE IF NOT EXISTS commitments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    tick INTEGER NOT NULL,
    digest TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trust_meta (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_facts (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    tick INTEGER NOT NULL,
    statement TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_facts_tick ON memory_facts(tick);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_facts_fts USING fts5(
    id UNINDEXED,
    statement,
    source,
    tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_facts_fts_vocab USING fts5vocab(memory_facts_fts, col);
CREATE TRIGGER IF NOT EXISTS trg_memory_facts_after_delete
AFTER DELETE ON memory_facts
BEGIN
    DELETE FROM memory_facts_fts WHERE id = OLD.id;
END;

CREATE TABLE IF NOT EXISTS action_intents (
    action_id TEXT PRIMARY KEY,
    adapter_id TEXT NOT NULL,
    payload_digest TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    episode_scope_id TEXT,
    effect_guarantee TEXT NOT NULL CHECK (effect_guarantee IN ('irreversible', 'idempotent', 'compensatable')),
    guarantee_evidence_json TEXT NOT NULL DEFAULT '{}',
    idempotency_key TEXT,
    status TEXT NOT NULL CHECK (status IN (
        'PREPARED', 'DISPATCHING', 'ACKNOWLEDGED', 'UNKNOWN', 'CANCELLED',
        'RECONCILED_APPLIED', 'RECONCILED_NOT_APPLIED',
        'RECONCILED_PARTIAL', 'RECONCILED_INDETERMINATE'
    )),
    attempts INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    error TEXT,
    resolution_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_action_intents_status ON action_intents(status, created_at);
CREATE TABLE IF NOT EXISTS action_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    action_id TEXT NOT NULL REFERENCES action_intents(action_id),
    from_status TEXT,
    to_status TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_action_events_action ON action_events(action_id, seq);
CREATE TABLE IF NOT EXISTS episode_scopes (
    scope_id TEXT PRIMARY KEY,
    adapter_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('OPEN', 'COMPLETED', 'ABANDONED')),
    metadata_json TEXT NOT NULL,
    result_json TEXT,
    resolution_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episode_scopes_status ON episode_scopes(status, created_at);
CREATE TABLE IF NOT EXISTS episode_scope_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL REFERENCES episode_scopes(scope_id),
    from_status TEXT,
    to_status TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episode_scope_events_scope ON episode_scope_events(scope_id, seq);
"""


def default_db_path():
    """Return the default SQLite store path under MARROW_DATA."""
    root = Path(os.environ.get("MARROW_DATA", str(Path(__file__).resolve().parents[1] / "data")))
    return root / "marrow.db"


def open_store(db_path=None):
    """Open and initialize a CognitiveStore."""
    path = default_db_path() if db_path is None else Path(db_path)
    return CognitiveStore(path)


class CognitiveStore:
    """Indexed, checkpointable SQLite WAL store for cognitive state."""

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        mkdir_durable(self.db_path.parent)
        self._checkpoint_dir = self.db_path.parent / "db_checkpoints"
        self._conn = self._connect()
        self._savepoint_counter = 0
        with self._conn:
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schema()

    def _migrate_schema(self):
        """Record and enforce forward SQLite PRAGMA user_version schema versioning."""
        cur_ver = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if cur_ver > DB_SCHEMA_VERSION:
            raise ValueError(
                f"CognitiveStore schema version {cur_ver} exceeds supported {DB_SCHEMA_VERSION}"
            )
        if cur_ver < 2:
            cur_ver = 2
            self._conn.execute("PRAGMA user_version = 2")
        if cur_ver < 3:
            columns = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(action_intents)")
            }
            if "guarantee_evidence_json" not in columns:
                self._conn.execute(
                    "ALTER TABLE action_intents ADD COLUMN "
                    "guarantee_evidence_json TEXT NOT NULL DEFAULT '{}'"
                )
            cur_ver = 3
            self._conn.execute("PRAGMA user_version = 3")
        if cur_ver < 4:
            columns = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(action_intents)")
            }
            if "episode_scope_id" not in columns:
                self._conn.execute(
                    "ALTER TABLE action_intents ADD COLUMN episode_scope_id TEXT"
                )
            cur_ver = 4
            self._conn.execute("PRAGMA user_version = 4")
        hyp_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(hypotheses)")
        }
        if "domain_tag" not in hyp_cols:
            self._conn.execute(
                "ALTER TABLE hypotheses ADD COLUMN domain_tag TEXT NOT NULL DEFAULT 'stateless'"
            )

    def schema_version(self):
        """Return active SQLite PRAGMA user_version schema number."""
        return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def apply_migrations(self, target_version, steps):
        """Run ordered forward SQL/callable migrations `{from_ver: sql_or_fn}` up to `target_version` atomically."""
        target = int(target_version)
        cur = self.schema_version()
        if target < cur:
            raise ValueError(f"cannot downgrade schema from {cur} to {target}")
        applied = []
        if cur == target:
            return {"from_version": cur, "to_version": cur, "applied": applied}
        start = cur
        with self._conn:
            while cur < target:
                if cur not in steps:
                    raise ValueError(f"missing SQLite migration step from version {cur} to {cur + 1}")
                step = steps[cur]
                if callable(step):
                    step(self._conn)
                elif isinstance(step, str):
                    self._conn.executescript(step)
                else:
                    raise TypeError(f"migration step {cur} must be SQL str or callable")
                cur += 1
                self._conn.execute(f"PRAGMA user_version = {cur}")
                applied.append(cur)
        return {"from_version": start, "to_version": cur, "applied": applied}

    def integrity_check(self):
        """Verify SQLite B-tree/page structural integrity via PRAGMA quick_check."""
        rows = [row[0] for row in self._conn.execute("PRAGMA quick_check").fetchall()]
        return {"ok": rows == ["ok"], "details": rows}

    def wal_checkpoint(self, mode="PASSIVE"):
        """Flush WAL frames cleanly back into main DB (`PASSIVE`/`FULL`/`RESTART`/`TRUNCATE`)."""
        if mode not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            raise ValueError(f"invalid WAL checkpoint mode {mode!r}")
        row = self._conn.execute(f"PRAGMA wal_checkpoint({mode})").fetchone()
        return {"busy": int(row[0]), "log_frames": int(row[1]), "checkpointed_frames": int(row[2])}

    def begin_episode_scope(self, scope_id, adapter_id, metadata_json):
        """Create a durable episode boundary, refusing to overwrite open work."""
        now = time.time()
        with self.transaction(durable=True):
            existing = self._conn.execute(
                "SELECT status FROM episode_scopes WHERE scope_id=?", (scope_id,)
            ).fetchone()
            if existing is not None:
                raise RuntimeError(
                    f"episode scope {scope_id!r} already exists in state {existing['status']!r}"
                )
            open_scope = self._conn.execute(
                "SELECT scope_id FROM episode_scopes WHERE status='OPEN' LIMIT 1"
            ).fetchone()
            if open_scope is not None:
                raise RuntimeError(
                    f"episode scope {open_scope['scope_id']!r} must be completed "
                    "or explicitly abandoned before another episode can start"
                )
            self._conn.execute(
                """INSERT INTO episode_scopes (
                    scope_id, adapter_id, status, metadata_json, created_at, updated_at
                ) VALUES (?, ?, 'OPEN', ?, ?, ?)""",
                (scope_id, adapter_id, metadata_json, now, now),
            )
            self._conn.execute(
                """INSERT INTO episode_scope_events
                   (scope_id, from_status, to_status, details_json, created_at)
                   VALUES (?, NULL, 'OPEN', ?, ?)""",
                (scope_id, metadata_json, now),
            )
            return dict(self._conn.execute(
                "SELECT * FROM episode_scopes WHERE scope_id=?", (scope_id,)
            ).fetchone())

    def get_episode_scope(self, scope_id):
        row = self._conn.execute(
            "SELECT * FROM episode_scopes WHERE scope_id=?", (scope_id,)
        ).fetchone()
        return None if row is None else dict(row)

    def list_episode_scopes(self, statuses=None, limit=1000):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        if statuses is None:
            rows = self._conn.execute(
                "SELECT * FROM episode_scopes ORDER BY created_at, scope_id LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            status_list = tuple(statuses)
            if not status_list:
                return []
            placeholders = ",".join("?" for _ in status_list)
            rows = self._conn.execute(
                f"SELECT * FROM episode_scopes WHERE status IN ({placeholders}) "
                "ORDER BY created_at, scope_id LIMIT ?",
                (*status_list, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def complete_episode_scope(self, scope_id, result_json):
        return self._transition_episode_scope(
            scope_id, "COMPLETED", result_json=result_json
        )

    def abandon_episode_scope(self, scope_id, resolution_json):
        return self._transition_episode_scope(
            scope_id, "ABANDONED", resolution_json=resolution_json
        )

    def _transition_episode_scope(
        self, scope_id, target_status, *, result_json=None, resolution_json=None
    ):
        now = time.time()
        with self.transaction(durable=True):
            row = self._conn.execute(
                "SELECT status FROM episode_scopes WHERE scope_id=?", (scope_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown episode scope {scope_id!r}")
            if row["status"] != "OPEN":
                raise RuntimeError(
                    f"episode scope {scope_id!r} cannot transition from {row['status']!r}"
                )
            if target_status == "COMPLETED":
                pending = self._conn.execute(
                    """SELECT action_id FROM action_intents
                       WHERE episode_scope_id=?
                         AND status NOT IN (
                             'ACKNOWLEDGED', 'RECONCILED_APPLIED', 'CANCELLED'
                         )
                       ORDER BY created_at, action_id LIMIT 1""",
                    (scope_id,),
                ).fetchone()
                if pending is not None:
                    raise RuntimeError(
                        f"episode scope {scope_id!r} has unresolved action "
                        f"{pending['action_id']!r}"
                    )
            self._conn.execute(
                """UPDATE episode_scopes
                   SET status=?, result_json=?, resolution_json=?, updated_at=?
                   WHERE scope_id=? AND status='OPEN'""",
                (target_status, result_json, resolution_json, now, scope_id),
            )
            details_json = resolution_json or result_json or "{}"
            self._conn.execute(
                """INSERT INTO episode_scope_events
                   (scope_id, from_status, to_status, details_json, created_at)
                   VALUES (?, 'OPEN', ?, ?, ?)""",
                (scope_id, target_status, details_json, now),
            )
            return dict(self._conn.execute(
                "SELECT * FROM episode_scopes WHERE scope_id=?", (scope_id,)
            ).fetchone())

    def episode_scope_event_history(self, scope_id):
        return [
            dict(row)
            for row in self._conn.execute(
                """SELECT * FROM episode_scope_events
                   WHERE scope_id=? ORDER BY seq""",
                (scope_id,),
            ).fetchall()
        ]

    def create_action_intent(
        self, action_id, adapter_id, payload_digest, payload_json,
        effect_guarantee, idempotency_key=None, guarantee_evidence_json="{}",
        episode_scope_id=None,
    ):
        """Durably create or retrieve an immutable action intent."""
        now = time.time()
        with self.transaction(durable=True):
            row = self._conn.execute(
                "SELECT * FROM action_intents WHERE action_id=?", (action_id,)
            ).fetchone()
            if row is not None:
                existing = dict(row)
                expected = (
                    adapter_id, payload_digest, payload_json,
                    effect_guarantee, guarantee_evidence_json, idempotency_key,
                    episode_scope_id,
                )
                actual = tuple(existing[key] for key in (
                    "adapter_id", "payload_digest", "payload_json",
                    "effect_guarantee", "guarantee_evidence_json", "idempotency_key",
                    "episode_scope_id",
                ))
                if actual != expected:
                    raise ValueError(f"action_id {action_id!r} was reused with different request data")
                return existing
            if episode_scope_id is not None:
                scope = self._conn.execute(
                    "SELECT adapter_id, status FROM episode_scopes WHERE scope_id=?",
                    (episode_scope_id,),
                ).fetchone()
                if (
                    scope is None
                    or scope["status"] != "OPEN"
                    or scope["adapter_id"] != adapter_id
                ):
                    raise ValueError(
                        f"episode scope {episode_scope_id!r} is missing, closed, "
                        "or belongs to another adapter"
                    )
            self._conn.execute(
                """INSERT INTO action_intents (
                    action_id, adapter_id, payload_digest, payload_json, episode_scope_id,
                    effect_guarantee, guarantee_evidence_json,
                    idempotency_key, status, attempts,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PREPARED', 0, ?, ?)""",
                (
                    action_id, adapter_id, payload_digest, payload_json, episode_scope_id,
                    effect_guarantee, guarantee_evidence_json,
                    idempotency_key, now, now,
                ),
            )
            self._conn.execute(
                """INSERT INTO action_events
                   (action_id, from_status, to_status, details_json, created_at)
                   VALUES (?, NULL, 'PREPARED', '{}', ?)""",
                (action_id, now),
            )
            return dict(self._conn.execute(
                "SELECT * FROM action_intents WHERE action_id=?", (action_id,)
            ).fetchone())

    def get_action_intent(self, action_id):
        row = self._conn.execute(
            "SELECT * FROM action_intents WHERE action_id=?", (action_id,)
        ).fetchone()
        return None if row is None else dict(row)

    def list_action_intents(self, statuses=None, limit=1000):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        if statuses is None:
            rows = self._conn.execute(
                "SELECT * FROM action_intents ORDER BY created_at, action_id LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            status_list = tuple(statuses)
            if not status_list:
                return []
            placeholders = ",".join("?" for _ in status_list)
            rows = self._conn.execute(
                f"SELECT * FROM action_intents WHERE status IN ({placeholders}) "
                "ORDER BY created_at, action_id LIMIT ?",
                (*status_list, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def transition_action_intent(
        self, action_id, expected_status, target_status, *,
        result_json=None, error=None, resolution_json=None,
    ):
        """Atomically transition one action and append its durable audit event."""
        allowed = {
            "PREPARED": {"DISPATCHING", "CANCELLED"},
            "DISPATCHING": {"ACKNOWLEDGED", "UNKNOWN"},
            "UNKNOWN": {
                "RECONCILED_APPLIED", "RECONCILED_NOT_APPLIED",
                "RECONCILED_PARTIAL", "RECONCILED_INDETERMINATE",
            },
            "ACKNOWLEDGED": {
                "RECONCILED_APPLIED", "RECONCILED_NOT_APPLIED",
                "RECONCILED_PARTIAL", "RECONCILED_INDETERMINATE",
            },
            "RECONCILED_PARTIAL": {
                "RECONCILED_APPLIED", "RECONCILED_NOT_APPLIED",
                "RECONCILED_PARTIAL", "RECONCILED_INDETERMINATE",
            },
            "RECONCILED_INDETERMINATE": {
                "RECONCILED_APPLIED", "RECONCILED_NOT_APPLIED",
                "RECONCILED_PARTIAL", "RECONCILED_INDETERMINATE",
            },
            "RECONCILED_NOT_APPLIED": {"DISPATCHING"},
        }
        if target_status not in allowed.get(expected_status, set()):
            raise ValueError(f"invalid action transition {expected_status!r} -> {target_status!r}")
        now = time.time()
        with self.transaction(durable=True):
            if target_status == "DISPATCHING":
                scope_binding = self._conn.execute(
                    """SELECT episode_scope_id FROM action_intents
                       WHERE action_id=?""",
                    (action_id,),
                ).fetchone()
                episode_scope_id = (
                    None if scope_binding is None else scope_binding["episode_scope_id"]
                )
                if episode_scope_id is not None:
                    scope = self._conn.execute(
                        "SELECT status FROM episode_scopes WHERE scope_id=?",
                        (episode_scope_id,),
                    ).fetchone()
                    if scope is None or scope["status"] != "OPEN":
                        raise RuntimeError(
                            f"action {action_id!r} is bound to a non-open episode scope"
                        )
                open_scope = self._conn.execute(
                    """SELECT scope_id FROM episode_scopes
                       WHERE status='OPEN'
                         AND scope_id != ?
                       ORDER BY created_at, scope_id LIMIT 1""",
                    (episode_scope_id or "",),
                ).fetchone()
                if open_scope is not None:
                    raise RuntimeError(
                        f"episode scope {open_scope['scope_id']!r} must be completed "
                        "or explicitly abandoned before unrelated actions can dispatch"
                    )
                unresolved = self._conn.execute(
                    """SELECT action_id FROM action_intents
                       WHERE status IN (
                           'DISPATCHING', 'UNKNOWN', 'RECONCILED_PARTIAL',
                           'RECONCILED_INDETERMINATE'
                       )
                         AND action_id != ?
                       ORDER BY created_at, action_id LIMIT 1""",
                    (action_id,),
                ).fetchone()
                if unresolved is not None:
                    raise RuntimeError(
                        f"action {unresolved['action_id']!r} must be reconciled "
                        "before another action can dispatch"
                    )
            cursor = self._conn.execute(
                """UPDATE action_intents
                   SET status=?, attempts=attempts + ?, result_json=?, error=?,
                       resolution_json=?, updated_at=?
                   WHERE action_id=? AND status=?""",
                (
                    target_status,
                    1 if target_status == "DISPATCHING" else 0,
                    result_json,
                    error,
                    resolution_json,
                    now,
                    action_id,
                    expected_status,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(
                    f"action {action_id!r} was not in expected state {expected_status!r}"
                )
            details = json.dumps(
                {"error": error, "resolution": resolution_json},
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            self._conn.execute(
                """INSERT INTO action_events
                   (action_id, from_status, to_status, details_json, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (action_id, expected_status, target_status, details, now),
            )
        return self.get_action_intent(action_id)

    def action_event_history(self, action_id):
        rows = self._conn.execute(
            "SELECT * FROM action_events WHERE action_id=? ORDER BY seq", (action_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp._q_tok USING fts5(body, tokenize='porter unicode61')")
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp._q_tok_v USING fts5vocab(temp, _q_tok, col)")
        return conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Close the underlying SQLite connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @contextlib.contextmanager
    def transaction(self, durable=False):
        """Create an atomic write boundary, optionally syncing the commit in WAL mode."""
        if not isinstance(durable, bool):
            raise ValueError("durable must be bool")
        if self._conn.in_transaction:
            synchronous = int(self._conn.execute("PRAGMA synchronous").fetchone()[0])
            if durable and synchronous != 2:
                raise RuntimeError("a durable transaction must be the outermost transaction")
            self._savepoint_counter += 1
            savepoint = f"marrow_tx_{self._savepoint_counter}"
            self._conn.execute(f"SAVEPOINT {savepoint}")
            try:
                yield
            except BaseException:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                self._conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                raise
            else:
                self._conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            return

        previous_synchronous = int(self._conn.execute("PRAGMA synchronous").fetchone()[0])
        restore_synchronous = durable and previous_synchronous != 2
        try:
            if restore_synchronous:
                self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        finally:
            if restore_synchronous:
                self._conn.execute(f"PRAGMA synchronous={previous_synchronous}")

    def snapshot(self):
        """Create a consistent SQLite backup checkpoint and return its id."""
        mkdir_durable(self._checkpoint_dir)
        existing = sorted(
            self._checkpoint_dir.glob("dbcp-*.db"),
            key=lambda p: int(p.stem.split("-")[1]),
        )
        next_num = int(existing[-1].stem.split("-")[1]) + 1 if existing else 1
        cp_id = f"dbcp-{next_num}"
        cp_path = self._checkpoint_dir / f"{cp_id}.db"
        with contextlib.closing(sqlite3.connect(str(cp_path))) as dst:
            with dst:
                self._conn.backup(dst)
        while len(existing) >= _MAX_DB_CHECKPOINTS:
            oldest = existing.pop(0)
            oldest.unlink(missing_ok=True)
        return cp_id

    def restore(self, checkpoint_id):
        """Restore the database from `checkpoint_id` with zero residue."""
        if not isinstance(checkpoint_id, str) or not checkpoint_id.startswith("dbcp-"):
            raise KeyError(checkpoint_id)
        cp_path = self._checkpoint_dir / f"{checkpoint_id}.db"
        if not cp_path.is_file():
            raise KeyError(checkpoint_id)
        with contextlib.closing(sqlite3.connect(str(cp_path))) as src:
            with self._conn:
                src.backup(self._conn)

    def log_episode(self, record):
        """Append one validated transition episode record and return row id."""
        if not isinstance(record, dict):
            raise ValueError("episode record must be a dict")
        session_id = str(record.get("session_id") or "").strip()
        env_id = str(record.get("env_id") or "").strip()
        action = str(record.get("action") or "").strip()
        action_schema = str(record.get("action_schema") or action).strip()
        if not session_id or not env_id or not action:
            raise ValueError("episode requires non-empty session_id, env_id, and action")
        tick = int(record.get("tick", 0))
        variation = int(record.get("variation", 0))
        is_int = 1 if record.get("is_intervention", True) else 0
        pre_json = json.dumps(record.get("pre_state", {}), sort_keys=True, allow_nan=False)
        post_json = json.dumps(record.get("post_state", {}), sort_keys=True, allow_nan=False)
        out_json = json.dumps(record.get("outcome", {}), sort_keys=True, allow_nan=False)
        created_at = float(record.get("created_at", time.time()))
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO episodes(
                    session_id, tick, env_id, variation, action, action_schema,
                    pre_state_json, post_state_json, outcome_json, is_intervention, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id, tick, env_id, variation, action, action_schema,
                    pre_json, post_json, out_json, is_int, created_at,
                ),
            )
            return int(cur.lastrowid)

    def query_episodes(self, env_id=None, action=None, limit=500):
        """Return matching episodes ordered oldest-to-newest within `limit`."""
        clauses = []
        params = []
        if env_id is not None:
            clauses.append("env_id = ?")
            params.append(env_id)
        if action is not None:
            clauses.append("action_schema = ?")
            params.append(action)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM (
                SELECT * FROM episodes {where} ORDER BY id DESC LIMIT ?
            ) ORDER BY id ASC
        """
        params.append(int(limit))
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "id": row["id"],
                "session_id": row["session_id"],
                "tick": row["tick"],
                "env_id": row["env_id"],
                "variation": row["variation"],
                "action": row["action"],
                "action_schema": row["action_schema"],
                "pre_state": json.loads(row["pre_state_json"]),
                "post_state": json.loads(row["post_state_json"]),
                "outcome": json.loads(row["outcome_json"]),
                "is_intervention": bool(row["is_intervention"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def log_experience(self, record):
        """Append a completed episode payload used to reconstruct derived models."""
        if not isinstance(record, dict):
            raise ValueError("experience record must be a dict")
        session_id = str(record.get("session_id") or "").strip()
        planner_mode = str(record.get("planner_mode") or "").strip()
        episode_id = str(record.get("episode_id") or "").strip()
        env_id = str(record.get("env_id") or "").strip()
        variation = record.get("variation")
        final_tick = record.get("final_tick")
        solved = record.get("solved")
        oracle = record.get("oracle")
        trajectory = record.get("trajectory")
        if not session_id or not planner_mode or not episode_id or not env_id:
            raise ValueError(
                "experience requires non-empty session_id, planner_mode, episode_id, and env_id"
            )
        if isinstance(variation, bool) or not isinstance(variation, int) or variation < 0:
            raise ValueError("experience variation must be an integer >= 0")
        if isinstance(final_tick, bool) or not isinstance(final_tick, int) or final_tick < 0:
            raise ValueError("experience final_tick must be an integer >= 0")
        if not isinstance(solved, bool):
            raise ValueError("experience solved must be bool")
        if not isinstance(oracle, dict) or not isinstance(trajectory, list):
            raise ValueError("experience oracle must be a dict and trajectory must be a list")
        oracle_json = json.dumps(oracle, sort_keys=True, allow_nan=False)
        trajectory_json = json.dumps(trajectory, sort_keys=True, allow_nan=False)
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO episode_experiences(
                    session_id, planner_mode, episode_id, env_id, variation, final_tick, solved,
                    oracle_json, trajectory_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    planner_mode,
                    episode_id,
                    env_id,
                    variation,
                    final_tick,
                    1 if solved else 0,
                    oracle_json,
                    trajectory_json,
                    float(record.get("created_at", time.time())),
                ),
            )
            return int(cur.lastrowid)

    def query_experiences(self, session_id=None, planner_mode=None):
        """Return completed episode experiences ordered by insertion."""
        clauses = []
        params = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(str(session_id))
        if planner_mode is not None:
            clauses.append("planner_mode = ?")
            params.append(str(planner_mode))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM episode_experiences {where} ORDER BY id ASC",
            params,
        ).fetchall()
        return [
            {
                "id": row["id"],
                "session_id": row["session_id"],
                "planner_mode": row["planner_mode"],
                "episode_id": row["episode_id"],
                "env_id": row["env_id"],
                "variation": row["variation"],
                "final_tick": row["final_tick"],
                "solved": bool(row["solved"]),
                "oracle": json.loads(row["oracle_json"]),
                "trajectory": json.loads(row["trajectory_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def latest_experience_id(self, planner_mode):
        """Return the largest experience row id for a planner mode, or zero."""
        row = self._conn.execute(
            "SELECT COALESCE(MAX(id), 0) AS latest_id FROM episode_experiences WHERE planner_mode = ?",
            (str(planner_mode),),
        ).fetchone()
        return int(row["latest_id"])

    def upsert_hypothesis(self, hypothesis):
        """Insert or update one predictive hypothesis record."""
        if not isinstance(hypothesis, dict) or not str(hypothesis.get("id", "")).strip():
            raise ValueError("hypothesis requires non-empty id")
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO hypotheses(
                    id, domain_tag, scope_json, action_schema, counts_json,
                    n_obs, n_int, n_eff, preq_nll, preq_brier, updated_tick
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    domain_tag=excluded.domain_tag,
                    scope_json=excluded.scope_json,
                    action_schema=excluded.action_schema,
                    counts_json=excluded.counts_json,
                    n_obs=excluded.n_obs,
                    n_int=excluded.n_int,
                    n_eff=excluded.n_eff,
                    preq_nll=excluded.preq_nll,
                    preq_brier=excluded.preq_brier,
                    updated_tick=excluded.updated_tick
                """,
                (
                    hypothesis["id"],
                    str(hypothesis.get("domain_tag") or "stateless"),
                    json.dumps(hypothesis.get("scope", {}), sort_keys=True, allow_nan=False),
                    str(hypothesis["action_schema"]),
                    json.dumps(hypothesis.get("counts", {}), sort_keys=True, allow_nan=False),
                    int(hypothesis.get("n_obs", 0)),
                    int(hypothesis.get("n_int", 0)),
                    float(hypothesis.get("n_eff", 0.0)),
                    float(hypothesis.get("preq_nll", 0.0)),
                    float(hypothesis.get("preq_brier", 0.0)),
                    int(hypothesis.get("updated_tick", 0)),
                ),
            )

    def load_hypotheses(self, action_schema=None):
        """Return stored predictive hypotheses."""
        if action_schema is None:
            rows = self._conn.execute("SELECT * FROM hypotheses ORDER BY id ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM hypotheses WHERE action_schema = ? ORDER BY id ASC",
                (action_schema,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "domain_tag": row["domain_tag"],
                "scope": json.loads(row["scope_json"]),
                "action_schema": row["action_schema"],
                "counts": json.loads(row["counts_json"]),
                "n_obs": row["n_obs"],
                "n_int": row["n_int"],
                "n_eff": row["n_eff"],
                "preq_nll": row["preq_nll"],
                "preq_brier": row["preq_brier"],
                "updated_tick": row["updated_tick"],
            }
            for row in rows
        ]

    def upsert_belief(self, belief):
        """Insert or update a source-cited belief and its FTS5 index."""
        bid = str(belief.get("id") or "").strip()
        prop = str(belief.get("proposition") or "").strip()
        src = str(belief.get("source_id") or "").strip()
        if not bid or not prop or not src:
            raise ValueError("belief requires non-empty id, proposition, and source_id")
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO beliefs(
                    id, proposition, source_id, prior_alpha, prior_beta,
                    post_alpha, post_beta, verified_count, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    proposition=excluded.proposition,
                    source_id=excluded.source_id,
                    prior_alpha=excluded.prior_alpha,
                    prior_beta=excluded.prior_beta,
                    post_alpha=excluded.post_alpha,
                    post_beta=excluded.post_beta,
                    verified_count=excluded.verified_count,
                    status=excluded.status
                """,
                (
                    bid, prop, src,
                    float(belief.get("prior_alpha", 1.0)),
                    float(belief.get("prior_beta", 1.0)),
                    float(belief.get("post_alpha", 1.0)),
                    float(belief.get("post_beta", 1.0)),
                    int(belief.get("verified_count", 0)),
                    str(belief.get("status", "unverified")),
                ),
            )
            self._conn.execute("DELETE FROM beliefs_fts WHERE id = ?", (bid,))
            self._conn.execute(
                "INSERT INTO beliefs_fts(id, proposition, source_id) VALUES (?, ?, ?)",
                (bid, prop, src),
            )

    def get_belief(self, belief_id):
        """Return one belief by id or None."""
        row = self._conn.execute("SELECT * FROM beliefs WHERE id = ?", (belief_id,)).fetchone()
        return dict(row) if row is not None else None

    def search_beliefs(self, query_text, limit=20):
        """Search beliefs via FTS5 tokens."""
        tokens = _FTS_TOKEN.findall(str(query_text).lower())
        filtered = list(dict.fromkeys(tokens))[:48]
        if not filtered:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in filtered)
        rows = self._conn.execute(
            """
            SELECT b.* FROM beliefs b
            JOIN beliefs_fts f ON b.id = f.id
            WHERE beliefs_fts MATCH ?
            ORDER BY bm25(beliefs_fts)
            LIMIT ?
            """,
            (fts_query, int(limit)),
        ).fetchall()
        return [dict(row) for row in rows]

    def record_fact(self, statement, tick=0, source="experience", confidence=1.0, metadata=None):
        """Persist one tick-stamped declarative fact into SQLite and Porter-stemmed FTS5 index."""
        return self.record_facts_batch([{
            "statement": statement,
            "tick": tick,
            "source": source,
            "confidence": confidence,
            "metadata": metadata,
        }])[0]

    def record_facts_batch(self, records):
        """Atomically persist multiple tick-stamped facts without ID collision across deletes."""
        if not records:
            return []
        row_ids = []
        with self.transaction():
            next_seq = int(self._conn.execute("SELECT COALESCE(MAX(seq), 0) FROM memory_facts").fetchone()[0]) + 1
            fact_rows = []
            fts_rows = []
            for offset, rec in enumerate(records):
                stmt = str(rec.get("statement") or "").strip()
                if not stmt:
                    raise ValueError("fact statement must be non-empty")
                seq_num = next_seq + offset
                fid = f"mfact-{seq_num}"
                src = str(rec.get("source") or "experience").strip() or "experience"
                tk = int(rec.get("tick", 0))
                conf = float(rec.get("confidence", 1.0))
                meta = json.dumps(rec.get("metadata") or {}, sort_keys=True, allow_nan=False)
                fact_rows.append((seq_num, fid, tk, stmt, src, conf, meta))
                fts_rows.append((fid, stmt, src))
                row_ids.append(fid)
            self._conn.executemany(
                "INSERT INTO memory_facts(seq, id, tick, statement, source, confidence, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                fact_rows,
            )
            self._conn.executemany(
                "INSERT INTO memory_facts_fts(id, statement, source) VALUES (?, ?, ?)",
                fts_rows,
            )
        return row_ids

    def delete_fact(self, fact_id):
        """Delete one stored fact atomically from SQLite and FTS5 index."""
        with self.transaction():
            cur = self._conn.execute("DELETE FROM memory_facts WHERE id = ?", (str(fact_id),))
            self._conn.execute("DELETE FROM memory_facts_fts WHERE id = ?", (str(fact_id),))
        return cur.rowcount > 0

    def verify_and_repair_fts(self):
        """Detect desynchronized or corrupted `memory_facts_fts` and `beliefs_fts` indexes and rebuild atomically."""
        fact_cnt = int(self._conn.execute("SELECT COUNT(*) FROM memory_facts").fetchone()[0])
        fts_cnt = int(self._conn.execute("SELECT COUNT(*) FROM memory_facts_fts").fetchone()[0])

        def _fts_needs_repair(base_sql, fts_sql, fts_table, base_table):
            try:
                with self.transaction():
                    self._conn.execute(f"INSERT INTO {fts_table}({fts_table}) VALUES('integrity-check')")
            except sqlite3.DatabaseError:
                return True
            cnt_base = int(self._conn.execute(f"SELECT COUNT(*) FROM {base_table}").fetchone()[0])
            cnt_fts = int(self._conn.execute(f"SELECT COUNT(*) FROM {fts_table}").fetchone()[0])
            if cnt_base != cnt_fts:
                return True
            diff_a = self._conn.execute(
                f"SELECT 1 FROM ({base_sql} EXCEPT {fts_sql}) LIMIT 1"
            ).fetchone()
            if diff_a is not None:
                return True
            diff_b = self._conn.execute(
                f"SELECT 1 FROM ({fts_sql} EXCEPT {base_sql}) LIMIT 1"
            ).fetchone()
            return diff_b is not None

        repaired_facts = _fts_needs_repair(
            "SELECT id, statement, source FROM memory_facts",
            "SELECT id, statement, source FROM memory_facts_fts",
            "memory_facts_fts",
            "memory_facts",
        )
        if repaired_facts:
            with self.transaction():
                self._conn.execute("DELETE FROM memory_facts_fts")
                self._conn.execute(
                    "INSERT INTO memory_facts_fts(id, statement, source) SELECT id, statement, source FROM memory_facts"
                )

        repaired_beliefs = _fts_needs_repair(
            "SELECT id, proposition, source_id FROM beliefs",
            "SELECT id, proposition, source_id FROM beliefs_fts",
            "beliefs_fts",
            "beliefs",
        )
        if repaired_beliefs:
            with self.transaction():
                self._conn.execute("DELETE FROM beliefs_fts")
                self._conn.execute(
                    "INSERT INTO beliefs_fts(id, proposition, source_id) SELECT id, proposition, source_id FROM beliefs"
                )

        return {
            "repaired": bool(repaired_facts or repaired_beliefs),
            "repaired_facts": repaired_facts,
            "repaired_beliefs": repaired_beliefs,
            "facts": fact_cnt,
            "fts_before": fts_cnt,
        }

    def _stem_query_terms(self, text):
        """Tokenize & Porter-stem `text` via SQLite's exact FTS5 tokenizer."""
        clean = " ".join(_FTS_TOKEN.findall(str(text).lower()))
        if not clean:
            return []
        with self.transaction():
            self._conn.execute("DELETE FROM temp._q_tok")
            self._conn.execute("INSERT INTO temp._q_tok(body) VALUES (?)", (clean,))
            rows = self._conn.execute("SELECT DISTINCT term FROM temp._q_tok_v WHERE col = 'body'").fetchall()
        return [r[0] for r in rows if len(r[0]) >= 2]

    def spontaneous_recall(self, observation_text, current_tick=None, limit=5, enabled=True):
        """Context-triggered IDF-weighted FTS5 Porter retrieval immune to SQL LIMIT eviction, noise floods, and stale overrides."""
        if not enabled:
            return []
        q_stems = self._stem_query_terms(observation_text)
        if not q_stems:
            return []
        total_docs = int(self._conn.execute("SELECT COUNT(*) FROM memory_facts").fetchone()[0])
        if total_docs <= 0:
            return []

        placeholders = ",".join("?" for _ in q_stems)
        vocab_rows = self._conn.execute(
            f"SELECT term, doc FROM memory_facts_fts_vocab WHERE col = 'statement' AND term IN ({placeholders})",
            q_stems,
        ).fetchall()
        if not vocab_rows:
            return []
        term_idf = {
            r[0]: math.log((total_docs + 1.0) / (float(r[1]) + 0.5))
            for r in vocab_rows
        }
        sorted_terms = sorted(term_idf.items(), key=lambda kv: (-kv[1], kv[0]))

        # Per-term retrieval on top sharp cues prevents multi-term distractors from filling SQL LIMIT cap.
        cand_map = {}
        per_term_cap = max(12, int(limit) * 3)
        for term, _ in sorted_terms[:12]:
            rows = self._conn.execute(
                """
                SELECT mf.*
                FROM memory_facts mf
                JOIN memory_facts_fts f ON mf.id = f.id
                WHERE memory_facts_fts MATCH ?
                ORDER BY mf.tick DESC, mf.confidence DESC
                LIMIT ?
                """,
                (f'"{term}"', per_term_cap),
            ).fetchall()
            for r in rows:
                cand_map[r["id"]] = r

        broad_terms = [t for t, _ in sorted_terms[:48]]
        if broad_terms:
            fts_q = " OR ".join(f'"{t}"' for t in broad_terms)
            rows = self._conn.execute(
                """
                SELECT mf.*
                FROM memory_facts mf
                JOIN memory_facts_fts f ON mf.id = f.id
                WHERE memory_facts_fts MATCH ?
                ORDER BY bm25(memory_facts_fts) ASC, mf.tick DESC
                LIMIT ?
                """,
                (fts_q, max(64, int(limit) * 12)),
            ).fetchall()
            for r in rows:
                cand_map[r["id"]] = r

        # Compute raw specificity (`max_idf + 0.15 * sqrt(other_idfs)`), then supersede only within connected components
        # sharing at least one rare cue (`df <= max(4, 0.2% of docs)`): e.g. verbose stale `mfact-1` and concise
        # correction `mfact-2` both share `CUE77X`, putting `mfact-2` (latest tick) at cluster top while never merging
        # unrelated recent distractors (such as `calibration`, df=5 < df=1).
        rare_df_cap = max(4, int(0.002 * total_docs))
        df_map = {rv[0]: float(rv[1]) for rv in vocab_rows}
        cur_t = int(current_tick) if current_tick is not None else 0
        raw_entries = []
        for fid, r in cand_map.items():
            doc_stems = set(self._stem_query_terms(r["statement"]))
            matched_terms = [t for t in doc_stems if t in term_idf]
            if not matched_terms:
                continue
            matched_idfs = sorted((term_idf[t] for t in matched_terms), reverse=True)
            spec_score = matched_idfs[0] + 0.15 * math.sqrt(sum(matched_idfs[1:]))
            rare_set = {t for t in matched_terms if df_map[t] <= rare_df_cap}
            raw_entries.append((fid, r, spec_score, rare_set))

        n_cand = len(raw_entries)
        parent = list(range(n_cand))

        def _find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        term_owner = {}
        for idx, (_, _, _, rare_set) in enumerate(raw_entries):
            for t in rare_set:
                if t in term_owner:
                    ra, rb = _find(idx), _find(term_owner[t])
                    if ra != rb:
                        parent[rb] = ra
                else:
                    term_owner[t] = idx

        comp_stats = {}
        for idx, (_, r, spec_score, rare_set) in enumerate(raw_entries):
            if not rare_set:
                continue
            root = _find(idx)
            tick_v = int(r["tick"])
            prev = comp_stats.get(root)
            if prev is None:
                comp_stats[root] = [tick_v, spec_score]
            else:
                if tick_v > prev[0]:
                    prev[0] = tick_v
                if spec_score > prev[1]:
                    prev[1] = spec_score

        ranked = []
        for idx, (fid, r, spec_score, rare_set) in enumerate(raw_entries):
            cur_tick_val = int(r["tick"])
            if rare_set:
                latest_tick, cluster_top_score = comp_stats[_find(idx)]
                effective_score = cluster_top_score if cur_tick_val == latest_tick else spec_score * 0.5
            else:
                effective_score = spec_score
            ranked.append((
                -round(effective_score, 9),
                -cur_tick_val,
                -float(r["confidence"]),
                fid,
                {
                    "id": fid,
                    "tick": cur_tick_val,
                    "age_ticks": max(0, cur_t - cur_tick_val),
                    "statement": r["statement"],
                    "source": r["source"],
                    "confidence": float(r["confidence"]),
                    "specificity_score": round(effective_score, 6),
                },
            ))
        ranked.sort(key=lambda item: item[:4])
        return [item[4] for item in ranked[: int(limit)]]

    def upsert_source(self, source):
        """Insert or update a source reliability record."""
        sid = str(source.get("source_id") or "").strip()
        if not sid:
            raise ValueError("source requires non-empty source_id")
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO sources(source_id, alpha, beta, claims_total, claims_verified, claims_falsified)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    alpha=excluded.alpha,
                    beta=excluded.beta,
                    claims_total=excluded.claims_total,
                    claims_verified=excluded.claims_verified,
                    claims_falsified=excluded.claims_falsified
                """,
                (
                    sid,
                    float(source.get("alpha", 1.0)),
                    float(source.get("beta", 1.0)),
                    int(source.get("claims_total", 0)),
                    int(source.get("claims_verified", 0)),
                    int(source.get("claims_falsified", 0)),
                ),
            )

    def get_source(self, source_id):
        """Return source reliability record or None."""
        row = self._conn.execute(
            "SELECT * FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def load_sources(self):
        """Return all stored source reliability records."""
        rows = self._conn.execute(
            "SELECT * FROM sources ORDER BY source_id ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def save_trust_meta(self, key, payload):
        """Persist named JSON state (adaptive trust tables, sensor accuracy)."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key must be a non-empty string")
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO trust_meta(key, value_json) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json
                """,
                (key, json.dumps(payload, sort_keys=True, allow_nan=False)),
            )

    def load_trust_meta(self, key):
        """Load named JSON state or return None."""
        row = self._conn.execute(
            "SELECT value_json FROM trust_meta WHERE key = ?", (key,)
        ).fetchone()
        return json.loads(row["value_json"]) if row is not None else None

    def upsert_skill(self, skill):
        """Insert or update an induced multi-step skill/option."""
        sid = str(skill.get("id") or "").strip()
        name = str(skill.get("name") or "").strip()
        if not sid or not name:
            raise ValueError("skill requires non-empty id and name")
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO skills(
                    id, name, preconditions_json, steps_json, effects_json,
                    attempts, successes, preq_success_rate, mdl_gain
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    preconditions_json=excluded.preconditions_json,
                    steps_json=excluded.steps_json,
                    effects_json=excluded.effects_json,
                    attempts=excluded.attempts,
                    successes=excluded.successes,
                    preq_success_rate=excluded.preq_success_rate,
                    mdl_gain=excluded.mdl_gain
                """,
                (
                    sid, name,
                    json.dumps(skill.get("preconditions", {}), sort_keys=True, allow_nan=False),
                    json.dumps(skill.get("steps", []), sort_keys=True, allow_nan=False),
                    json.dumps(skill.get("effects", {}), sort_keys=True, allow_nan=False),
                    int(skill.get("attempts", 0)),
                    int(skill.get("successes", 0)),
                    float(skill.get("preq_success_rate", 0.0)),
                    float(skill.get("mdl_gain", 0.0)),
                ),
            )

    def load_skills(self):
        """Return all stored skills."""
        rows = self._conn.execute("SELECT * FROM skills ORDER BY id ASC").fetchall()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "preconditions": json.loads(row["preconditions_json"]),
                "steps": json.loads(row["steps_json"]),
                "effects": json.loads(row["effects_json"]),
                "attempts": row["attempts"],
                "successes": row["successes"],
                "preq_success_rate": row["preq_success_rate"],
                "mdl_gain": row["mdl_gain"],
            }
            for row in rows
        ]

    def upsert_causal_edge(self, edge):
        """Insert or update a causal/associational edge."""
        cause = str(edge.get("cause") or "").strip()
        effect = str(edge.get("effect") or "").strip()
        if not cause or not effect:
            raise ValueError("causal edge requires non-empty cause and effect")
        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO causal_edges(cause, effect, status, ate, obs_support, int_support, confounder_note)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cause, effect) DO UPDATE SET
                    status=excluded.status,
                    ate=excluded.ate,
                    obs_support=excluded.obs_support,
                    int_support=excluded.int_support,
                    confounder_note=excluded.confounder_note
                """,
                (
                    cause, effect,
                    str(edge.get("status", "associational")),
                    None if edge.get("ate") is None else float(edge["ate"]),
                    int(edge.get("obs_support", 0)),
                    int(edge.get("int_support", 0)),
                    str(edge.get("confounder_note", "")),
                ),
            )

    def load_causal_edges(self):
        """Return all stored causal edges."""
        rows = self._conn.execute(
            "SELECT * FROM causal_edges ORDER BY cause ASC, effect ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def record_commitment(self, session_id, tick, digest, payload):
        """Record an identity/state commitment checkpoint."""
        with self.transaction():
            cur = self._conn.execute(
                "INSERT INTO commitments(session_id, tick, digest, payload_json) VALUES (?, ?, ?, ?)",
                (
                    str(session_id),
                    int(tick),
                    str(digest),
                    json.dumps(payload, sort_keys=True, allow_nan=False),
                ),
            )
            return int(cur.lastrowid)

    def load_commitments(self, session_id=None, limit=50):
        """Return stored commitment records oldest-to-newest (optionally filtered by `session_id`)."""
        if session_id is None:
            rows = self._conn.execute(
                "SELECT * FROM (SELECT * FROM commitments ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                (int(limit),),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM (SELECT * FROM commitments WHERE session_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                (str(session_id), int(limit)),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "session_id": row["session_id"],
                "tick": int(row["tick"]),
                "digest": row["digest"],
                "payload": json.loads(row["payload_json"]),
            }
            for row in rows
        ]
