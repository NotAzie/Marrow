# memory/sqlite_store.py

**Purpose:** Provide indexed, transactional SQLite WAL + FTS5 persistence for factored transitions, replayable completed-episode experiences, predictive hypotheses, Bayesian beliefs, source reliability, causal edges, skills, durable action intents, and checkpoints.

**Signature:**
- `default_db_path() -> Path`
- `open_store(db_path=None) -> CognitiveStore`
- `CognitiveStore(db_path)` with methods `close()`, `transaction(durable=False)`, `snapshot()`, `restore(checkpoint_id)`, `create_action_intent(...)`, `get_action_intent(action_id)`, `list_action_intents(...)`, `transition_action_intent(...)`, `action_event_history(action_id)`, `log_episode(record)`, `query_episodes(env_id=None, action=None, limit=500)`, `log_experience(record)`, `query_experiences(session_id=None, planner_mode=None)`, `latest_experience_id(planner_mode)`, `upsert_hypothesis(hypothesis)`, `load_hypotheses(action_schema=None)`, `upsert_belief(belief)`, `search_beliefs(query_text, limit=20)`, `get_belief(belief_id)`, `upsert_source(source)`, `get_source(source_id)`, `load_sources()`, `save_trust_meta(key, payload)`, `load_trust_meta(key)`, `upsert_skill(skill)`, `load_skills()`, `upsert_causal_edge(edge)`, `load_causal_edges()`, `record_commitment(session_id, tick, digest, payload)`

**Inputs:** Non-empty `db_path` (or `$MARROW_DATA/marrow.db`), JSON-serializable structured records with explicit provenance fields.

**Outputs:** Indexed query results as fresh Python dicts/lists and consistent SQLite backup checkpoint IDs.

**Failure modes:** Malformed records, missing required provenance/keys, invalid/missing checkpoint IDs, or transaction failures raise `ValueError`, `KeyError`, or the underlying SQLite exception without silent success.

**Invariant:** Schema version 3 uses WAL with `synchronous=NORMAL`. Each record write commits atomically; `transaction()` starts an outer `BEGIN IMMEDIATE` and nests through savepoints so method-level writes can participate in one all-or-none group. `transaction(durable=True)` temporarily uses `synchronous=FULL` for its outer commit and restores the connection setting afterward; it cannot upgrade an already-open non-durable transaction. A learned episode's transition rows, replayable experience, planner/model/trust state, and commitment commit together in such a durable transaction. Completed experience rows retain the data needed to rebuild trajectory-derived world-model tables. Action intents and append-only action transition events are stored in the dedicated action journal and use durable transactions. The runtime keeps that journal outside checkpoint-restored roots so a rollback cannot erase action evidence. `restore(checkpoint_id)` reverts this store's tables and FTS indices to the exact snapshot state with zero residue. Power-loss guarantees remain subject to SQLite's VFS and storage hardware honoring sync requests.
