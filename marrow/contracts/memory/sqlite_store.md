# memory/sqlite_store.py

**Purpose:** Provide indexed, transactional SQLite WAL + FTS5 persistence for factored transitions, replayable completed-episode experiences, predictive hypotheses, Bayesian beliefs, source reliability, causal edges, skills, and checkpoints.

**Signature:**
- `default_db_path() -> Path`
- `open_store(db_path=None) -> CognitiveStore`
- `CognitiveStore(db_path)` with methods `close()`, `snapshot()`, `restore(checkpoint_id)`, `log_episode(record)`, `query_episodes(env_id=None, action=None, limit=500)`, `log_experience(record)`, `query_experiences(session_id=None, planner_mode=None)`, `latest_experience_id(planner_mode)`, `upsert_hypothesis(hypothesis)`, `load_hypotheses(action_schema=None)`, `upsert_belief(belief)`, `search_beliefs(query_text, limit=20)`, `get_belief(belief_id)`, `upsert_source(source)`, `get_source(source_id)`, `load_sources()`, `save_trust_meta(key, payload)`, `load_trust_meta(key)`, `upsert_skill(skill)`, `load_skills()`, `upsert_causal_edge(edge)`, `load_causal_edges()`, `record_commitment(session_id, tick, digest, payload)`

**Inputs:** Non-empty `db_path` (or `$MARROW_DATA/marrow.db`), JSON-serializable structured records with explicit provenance fields.

**Outputs:** Indexed query results as fresh Python dicts/lists and consistent SQLite backup checkpoint IDs.

**Failure modes:** Malformed records, missing required provenance/keys, or invalid/missing checkpoint IDs raise `ValueError` or `KeyError` without partial writes.

**Invariant:** Each record write commits atomically under SQLite WAL; completed experience rows retain the per-episode data needed to rebuild trajectory-derived world-model tables. `restore(checkpoint_id)` reverts all tables and FTS indices to the exact snapshot state with zero residue. Multi-record organism checkpoints span several transactions and are not atomic as a group.
