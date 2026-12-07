"""Transactional SQLite WAL + FTS5 cognitive store. Contract: contracts/memory/sqlite_store.md"""

import contextlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

from marrow.storage import mkdir_durable

_FTS_TOKEN = re.compile(r"[a-z0-9_]+")
_MAX_DB_CHECKPOINTS = 32
DB_SCHEMA_VERSION = 1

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

CREATE TABLE IF NOT EXISTS hypotheses (
    id TEXT PRIMARY KEY,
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
        if cur_ver < DB_SCHEMA_VERSION:
            self._conn.execute(f"PRAGMA user_version = {DB_SCHEMA_VERSION}")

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

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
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
        with self._conn:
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

    def upsert_hypothesis(self, hypothesis):
        """Insert or update one predictive hypothesis record."""
        if not isinstance(hypothesis, dict) or not str(hypothesis.get("id", "")).strip():
            raise ValueError("hypothesis requires non-empty id")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO hypotheses(
                    id, scope_json, action_schema, counts_json,
                    n_obs, n_int, n_eff, preq_nll, preq_brier, updated_tick
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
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
        with self._conn:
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
        if not tokens:
            return []
        fts_query = " OR ".join(tokens[:12])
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

    def upsert_source(self, source):
        """Insert or update a source reliability record."""
        sid = str(source.get("source_id") or "").strip()
        if not sid:
            raise ValueError("source requires non-empty source_id")
        with self._conn:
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
        with self._conn:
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
        with self._conn:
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
        with self._conn:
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
        with self._conn:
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
