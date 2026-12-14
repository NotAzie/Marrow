# Evidence: Tier 0 `persistent memory`

- **Type:** `verified knowledge` (behavioral proof) + recorded uncertainty bounds
- **Capability Definition (`PROMPT.md`):** `retrieves a specific fact from 5000 ticks ago, unprompted, correctly`
- **Status Earned:** `FUNCTIONAL` (`20/20` blind runs, state reset & cold disk reload between runs, ablated & Breaker-cleared)
- **Test Suite:** [`regression/test_t0_persistent_memory.py`](file:///home/Azie/marrow/regression/test_t0_persistent_memory.py) executed via `.venv/bin/python -W error::ResourceWarning regression/run_regression.py` -> `Ran 3 tests in 1.739s OK` + `marrow.tests.test_conformance` `15/15 OK`.
- **Implementation:**
  - [`marrow/memory/sqlite_store.py`](file:///home/Azie/marrow/marrow/memory/sqlite_store.py) (`memory_facts`, `memory_facts_fts USING fts5(..., tokenize='porter unicode61')`, `memory_facts_fts_vocab`, `trg_memory_facts_after_delete`, `record_fact`, `record_facts_batch`, `delete_fact`, `spontaneous_recall`)
  - [`marrow/runtime/kernel.py`](file:///home/Azie/marrow/marrow/runtime/kernel.py) (`perceive` via `step_transaction` 2PC, `remember_fact`, `memory_assisted_action`)
- **Blind Run Protocol (`N=20`):** Every run uses an isolated temp directory, unique `Rng` seed, deleted-fact orphan test, stale high-confidence verbose entry vs lower-confidence concise negated correction at `age >= 5,050` ticks, `80` seven-word distractors (exceeding SQL `LIMIT 60`), `4,920` filler facts, `5` fresh `df=5` recent distractors at ticks `5090..5094`, `70` hex timestamp flood tokens before cue, two cold `RuntimeKernel` restarts, and native `memory_assisted_action()` selecting `use {new_secret}`.

## Prior & Brier History
- Rev 1 (`p=0.90`): Falsified by Breaker (`Brier = 0.81`, [`failures/001_t0_persistent_memory.md`](file:///home/Azie/marrow/failures/001_t0_persistent_memory.md))
- Rev 2 (`p=0.85`): Falsified by Breaker (`Brier = 0.7225`, [`failures/002_t0_persistent_memory_rev2.md`](file:///home/Azie/marrow/failures/002_t0_persistent_memory_rev2.md))
- Rev 3: Falsified by Breaker (`failures/003_t0_persistent_memory_rev3.md`)
- Rev 4 (`p=0.85`): **`20/20` (`y=1.0`, `Brier = (0.85 - 1.0)^2 = 0.0225`)**

## Breaker Verdict & Remaining Honest Scope
- Skeptical Breaker (`6100807f`) issued **PASS**: SQL `LIMIT` eviction, component-scoped supersession, delete hygiene, 2PC persistence, and `age_ticks >= 5000` verified directly on disk.
- Non-blocking higher-tier boundaries noted by Breaker: lexical/Porter-stem matching only (no disjoint-vocabulary synonyms/embeddings yet — Tier 1/2), 6-marker clause negation heuristic in `memory_assisted_action`, and `sorted_terms[:12]` cap when an observation simultaneously packs `>12` distinct `df=1` entities alongside `60+` heavy distractors.
