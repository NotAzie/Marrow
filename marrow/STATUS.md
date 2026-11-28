# STATUS

Rewritten 2026-11-29 (Asia/Kolkata). All 35 implementation modules are DONE.
The full suite passes 283 tests after the shared subject-classifier refactor.
The required 90-minute wall-clock soak is IN PROGRESS in isolated
`/tmp/marrow-90m-final-data` and
`/tmp/marrow-90m-final-sandbox` roots.

| Layer | Modules | Status | Tests |
| --- | --- | --- | --- |
| core | `rng`, `clock`, `state`, `drives`, `tick` | DONE | `test_core`, `test_whole_organism` |
| memory | `episodic`, `semantic`, `index`, `consolidate` | DONE | `test_memory`, `test_whole_organism` |
| cognition | `goals`, `plan`, `verify`, `critic` | DONE | `test_cognition`, `behavior/test_patterns` |
| senses | `fs`, `web`, `papers`, `user` | DONE | `test_senses`, `test_research` |
| hands | `sandbox`, `checkpoint`, `rollback`, `exec` | DONE | `test_hands`, `test_lifecycle` |
| body | `budget`, `health`, `watchdog`, `lifecycle` | DONE | `test_body`, `test_lifecycle`, `test_whole_organism` |
| self | `model`, `narrative`, `journal`, `docs` | DONE | `test_self`, `test_whole_organism` |
| research | `extract`, `beliefs`, `explore` | DONE | `test_research`, `test_lifecycle` |
| comms | `report` | DONE | `test_comms` |
| entry | `config.py`, `main.py` | DONE | `test_entry` |

Latest verification:

- [x] Full tree imports clean; compileall passes. Stdlib-only except lazy
      `pypdf` extraction.
- [x] Full suite: 283 tests pass; no failures.
- [x] Verifier isolation: artifact and criteria only, demonstrated by good/bad
      artifacts under identical criteria.
- [x] Rollback residue tests pass, including persistence failure.
- [x] Seeded deterministic trace test passes.
- [x] Watchdog budget, timeout, and repeated-action tests pass.
- [x] Accelerated 24-hour run: 1,440 ticks, 37 lifecycle rests, all 10 checks
      pass with typed-subject classification; report
      `/tmp/marrow-accelerated8-report.json`.
- [ ] Wall-clock 90-minute run and ten final behavior checks: running; report
      target `/tmp/marrow-90m-final-report.json`.
- [x] `main.py` starts and ticks; restart restores committed state.

The fixed-seed post-hardening 400-tick audit and preserved before-change
baseline are recorded in `BEHAVIOR.md`. The 90-minute run is needed to assess
longer-run stability and behavior; accelerated time does not replace it.
