# Evidence: Tier 0 `autopoiesis`

- **Capability:** `autopoiesis` ("repairs own broken component without prompt")
- **Tier:** Tier 0
- **Status:** `FUNCTIONAL`
- **Belief:** [beliefs/t0_autopoiesis.md](beliefs/t0_autopoiesis.md)
- **Ablation:** [ablate/t0_autopoiesis.md](ablate/t0_autopoiesis.md)
- **Regression Test:** [regression/test_t0_autopoiesis.py](regression/test_t0_autopoiesis.py)

## Blind Run Results
- **Runs:** `20/20` passed (`test_autonomous_component_repair_without_prompt_20_runs`), plus `20/20` ablation failures (`test_ablation_without_autopoiesis_fails_on_broken_components`), plus `0` regressions across all `9` tests in `regression/run_regression.py` and `15/15` in `marrow.tests.test_conformance` under `-W error::ResourceWarning`.
- **Prior probability:** `0.85`
- **Observed outcome:** `1.0`
- **Brier score:** `(0.85 - 1.0)^2 = 0.0225`

## What Was Tested
1. `state.json` fault rotation across 20 blind seeds (truncated JSON, wrong-schema `[]`, empty file, deleted/missing file) reconstituted unprompted from `step_transaction()` post-commit checkpoints (without manual `checkpoint.save()`), plus corrupt `state.json` with zero checkpoints quarantined to `state.json.corrupt` and reinitialized cleanly.
2. `memory_facts_fts` and `beliefs_fts` desynchronization (both full wipe and same-count stale row corruption) detected via `integrity-check` + `COUNT(*)` + bidirectional `EXCEPT` parity in `CognitiveStore.verify_and_repair_fts()` and rebuilt atomically.
3. `PluginManager` quarantined hook recovery (`<= 2` bounded attempts per session) via `self_heal()`.
4. Stale caller `State` passed to `perceive()` after disk corruption does not overwrite reconstituted `state.json`.

## Adversarial / Reviewer Objections & Resolution
- **Reviewer `e967eb90` (`failures/007_autopoiesis_review.md`):** Exposed count-only FTS5 check, missing `state.json` / zero-checkpoint crash, pre-state checkpoint lag in `step_transaction()`, stale `State` clobber in `perceive()`, and tautological `checkpoint.save()` in test. All 5 fixed and verified.
- **Reviewer `77171279`:** Exposed `checkpoint.save(next_state)` inside `try/except` in `step_transaction()` (which could call `coordinator.abort(intent)` after `commit()`), plus `EXCEPT` duplicate-row edge case. Both fixed; `77171279` issued **Verdict: PASS**.

## Remaining Unproven
- `autopoiesis` is `FUNCTIONAL` (not `ROBUST`): if both `state.json` and all checkpoints are simultaneously corrupted, `self_heal()` falls back to `tick=0` reinitialization rather than reconstructing arbitrary `self_model` fields from event logs.
