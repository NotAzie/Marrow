# Failure 007: Tier 0 `autopoiesis` Systems Review Findings

- **Date:** 2026-12-13
- **Reviewer:** `e967eb90` (Systems Code Reviewer)
- **Verdict:** `FAIL` (held at `ABSENT` before fixes)

## What Was Wrong
1. `CognitiveStore.verify_and_repair_fts()` only checked `COUNT(*)` equality between `memory_facts` and `memory_facts_fts`, missing same-count stale/corrupted FTS5 rows and ignoring `beliefs_fts`.
2. `RuntimeKernel.self_heal()` gated state recovery on `self._state_path.is_file()`, so deleted `state.json` with intact checkpoints silently reset to `tick=0`, and corrupt `state.json` with zero checkpoints left the corrupt file on disk and crashed `load_or_init_state()`.
3. `step_transaction()` only saved pre-state checkpoints in `TransactionCoordinator.begin()`, lagging 1 tick behind committed `state.json` unless `checkpoint.save()` was called manually.
4. `perceive(state, ...)` ran `self_heal()` and then passed the caller's potentially stale `state` into `step_transaction()`, overwriting reconstituted `state.json`.
5. `beliefs/t0_autopoiesis.md` overstated mechanisms not yet wired, and `regression/test_t0_autopoiesis.py` manually called `checkpoint.save()`, only wiped FTS5 rows (`COUNT(*)=0`), and ran only 1 ablation iteration.

## Rule Changed
- Never check index/replica synchronization by `COUNT(*)` alone; verify set/content parity (`EXCEPT`) and FTS5 integrity.
- Self-healing tests must never mask missing runtime checkpoints with manual `checkpoint.save()`, and ablation tests must cover all injected fault modes across N=20 runs.
