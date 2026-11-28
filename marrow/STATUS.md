# STATUS

Rewritten on 2026-11-28. All 35 package modules are DONE. The project venv
suite passes 247 tests with zero skips; compileall passes. v7 was stopped at
tick 2,706 after research exhausted the first ten results per topic. A clean
100 tick proof passed, and the paged, persistent-source v8 soak started at
2026-11-28 18:57 UTC; no full-day result is claimed yet.

| Layer | Modules | Status | Tests |
| --- | --- | --- | --- |
| core | `rng`, `clock`, `state`, `drives`, `tick` | DONE | `test_core`, `test_whole_organism` |
| memory | `episodic`, `semantic`, `index`, `consolidate` | DONE | `test_memory` |
| cognition | `goals`, `plan`, `verify`, `critic` | DONE | `test_cognition` |
| senses | `fs`, `web`, `papers`, `user` | DONE | `test_senses` |
| hands | `sandbox`, `checkpoint`, `rollback`, `exec` | DONE | `test_hands` |
| body | `budget`, `health`, `watchdog`, `lifecycle` | DONE | `test_body`, `test_lifecycle`, `test_whole_organism` |
| self | `model`, `narrative`, `journal`, `docs` | DONE | `test_self` |
| research | `extract`, `beliefs`, `explore` | DONE | `test_research`, `test_lifecycle` |
| comms | `report` | DONE | `test_comms` |
| entry | `config.py`, `main.py` | DONE | `test_entry` |

Test counts by file: conformance 11, core 27, memory 20, cognition 33, senses
26, hands 32, body 16, lifecycle 7, self 24, research 19, comms 6,
whole-organism 8, entry 18. Total: 247.

Definition of done:

- [x] Full tree imports clean; stdlib only except lazy `pypdf` use in extraction.
- [x] Full test suite green, at least one test per module (247 tests).
- [x] Verifier isolation proven with good and bad artifacts under identical
      criteria; structural check forbids planner imports.
- [x] Rollback residue test passes, including state persistence failure.
- [x] Determinism test passes: same seed and state produce identical trace.
- [x] Watchdog trips on budget, timeout, and repeated action.
- [x] Bounded proof: 100 ticks, 2 rests, no failure, 0 degraded samples,
      7.34 ticks/s, 201,735 data bytes, 87,810 checkpoint bytes. The durable
      ledger records both a failed oversized source and an on-topic read.
- [ ] 24-hour soak of the current build: RUNNING in isolated `/tmp` roots
      since 2026-11-28 18:57 UTC; no full-day result is claimed. v6 was
      interrupted at tick 1,366 for a scheduling fix and v7 at tick 2,706 for
      research pagination and source-retention fixes.
- [x] `main.py` starts and ticks; restart restores committed state from
      `$MARROW_DATA/state.json`.

Short bounded runs prove only short-run behavior. They do not prove day-long
stability or open-ended learning; those remain unverified.
