# STATUS

## Research gate

P0–P15 survey is DONE (documentation only). No capability is newly claimed or
implemented from this audit. Each integration hypothesis requires an
independent benchmark before code is selected. See `RESEARCH_ROADMAP.md` and
`PROBLEM_MAP.md`.

Rewritten 2026-11-30 (Asia/Kolkata). All 38 implementation modules are DONE.
Latest full suite: 386 tests passed in 1,274.275 seconds with the documented
project-venv command and network/loopback access enabled for existing live
source and local-server tests. Focused calibration, capability, conformance,
and lifecycle checks pass 41 tests. `compileall` and `git diff --check` pass;
the project venv includes `pypdf`. The prior P1 run hit a transient HTTP 429 from live
arXiv search; after a 30-second backoff, that unchanged test passed.
Accelerated 24-hour run 11 passed all ten final gates (1,440 ticks, 276 actual
rest transitions); after hour 7, all hourly gates passed. Wall-clock run v3
completed 5,609 ticks in 5,400.22 seconds with 1,086 rests, zero degraded
samples, no failure, and 10/10 behavior checks. The post-change fixed-seed
400-tick audit completed in 150.82 seconds with 74 rests (18.5%); its ten
behavior gates pass.
The accelerated and 90-minute soak figures predate the outcome-grounded
composition and empirical world-model changes. The world model has a full test
suite and an isolated 10-tick live run (41 recorded transitions), but no new
long soak yet. Its rollout composes only connected exact-support transitions;
it does not generalize or provide calibrated causal counterfactuals.

| Layer | Modules | Status | Tests |
| --- | --- | --- | --- |
| core | `rng`, `clock`, `state`, `drives`, `tick` | DONE | `test_core`, `test_whole_organism` |
| memory | `episodic`, `semantic`, `index`, `consolidate` | DONE | `test_memory`, `test_whole_organism` |
| cognition | `goals`, `plan`, `verify`, `critic`, `world_model`, `tasks` | DONE | `test_cognition`, `test_world_model`, `test_tasks`, `behavior/test_patterns` |
| senses | `fs`, `web`, `papers`, `user` | DONE | `test_senses`, `test_research` |
| hands | `sandbox`, `checkpoint`, `rollback`, `exec` | DONE | `test_hands`, `test_lifecycle` |
| body | `budget`, `health`, `watchdog`, `lifecycle` | DONE | `test_body`, `test_lifecycle`, `test_whole_organism` |
| self | `model`, `narrative`, `journal`, `docs`, `capabilities` | DONE | `test_self`, `test_capabilities`, `test_whole_organism` |
| research | `extract`, `beliefs`, `explore` | DONE | `test_research`, `test_lifecycle` |
| comms | `report` | DONE | `test_comms` |
| entry | `config.py`, `main.py` | DONE | `test_entry` |

## Project objective status

The attached P0–P15 objective is not complete. The Phase 1 audit is recorded in
`PROBLEM_MAP.md`. P0 is partially implemented: external inbox contracts carry
task objectives, ordered sandbox actions, and detached acceptance criteria;
the parser rejects contracts unless every action has matching acceptance
coverage; regression tests prove partial multi-step contracts are refused. Tasks
are checkpointed in a bounded FIFO and committed only when
every action and its supplied predicates pass. External task outcomes are kept separate
from operation-skill learning. Autonomous drive-generated goals still lack
external acceptance, and predicate truth does not prove the objective's value.
The 38-module “DONE” table above means their
current contracts/tests are implemented; it does not mean the larger P0–P15
capabilities are solved.

P9 is partially improved: bounded external projects can persist ordered
milestones through the checkpointed queue. Each milestone is independently
verified and commits separately; a failing milestone rolls back its own tick
and remains queued. Tests cover ordered execution across resumed state and
zero-residue rollback. This does not add autonomous project generation,
dependency planning, reprioritization, or value assessment. The full suite
passes 382 tests after this change.

P1 is partially improved: action-relevant captures include workspace state,
semantic-store fingerprint, and budget. This adds observable knowledge and
resource consequences but remains a local digital environment; physical/social
consequences and broad world grounding are absent.

P2 is partially improved: action choice now adapts to independently verified
per-operation task-success outcomes with a bounded exposure exploration band.
Procedural learning now induces parameterized exact-structure routines from two accepted examples and replays them under fresh task criteria. It still learns no step optimization, semantic preconditions, cross-structure transfer, or autonomous routine selection.

P10 is partially improved: after two distinct accepted task episodes with the
same operation/argument type structure and varying scalar values, the self-model
induces a persistent typed-slot routine. Inbox contracts can bind new values;
expanded actions remain checkpointed and require fresh external acceptance.
This does not optimize procedures or autonomously select them. End-to-end
induction, binding, verification, and invalid-reference tests pass; the complete
378-test suite passes in 914.053 seconds.

P13 is partially improved: the pure drive-derived affect label now applies
deterministic seeded tie weights among equally ranked eligible actions. The
mapping remains hand-authored and bounded, and is not evidence of felt emotion
or adaptive values. Tests confirm the five affect labels produce different
seeded action-choice distributions under equal operation evidence; competence
ranking and exposure exploration remain intact. The full suite passes 373 tests.

P3 is partially improved: dry-run planning can branch through sequences of
exactly connected observed transitions and report provenance, unknown mass, and
branch-cap loss. It does not generalize, model interventions, or infer unseen
futures; most novel plans therefore remain partially or wholly unknown.

P4 is partially improved: `world_model.hypothesize(action)` compares outcome
distributions across sufficiently supported before-state feature values and
returns competing source-linked observational hypotheses plus a next
discriminating observation. `evaluate_hypothesis(candidate)` excludes training
episodes and compares candidate and baseline Brier scores on later exact-action
episodes. This is a small-sample predictive check, not causal evidence.
Autonomous experiment selection remains absent.

P5 is partially improved: `world_model.calibrate()` computes prequential
multiclass Brier score and top-label expected calibration error from stored
transition outcomes, using only earlier same-key evidence. `beliefs.resolve()`
records a single independently sourced binary outcome per semantic fact under
a checkpoint; `beliefs.calibration()` reports Brier and five-bin ECE while
leaving the original confidence unchanged. Outcome sources are external and
unauthenticated, so this is calibration against supplied assessments, not
proof of truth or a confidence-update rule.
Checkpointed rest also seeks source-backed counterevidence for unreviewed
beliefs at confidence <= 0.4. This is lexical screening and does not establish
claim truth; unreachable or empty searches are not disproof.

Latest verification:

- [x] P1 local-world-state enhancement: 350 tests pass in 969.563 seconds, including behavior gates; five-second tick timeout unchanged.
- [x] P2 action-selection adaptation: full 352-test suite passes in 793.465 seconds; all 11 seeded behavior checks pass in 854.977 seconds; five-second timeout unchanged.
- [x] P3 bounded transition rollout: 358-test full suite passes in 859.746 seconds; planner output exposes exact-support branches, unknown mass, and branch-cap loss; five-second timeout unchanged.
- [x] P4 observational hypothesis generation: exact-action candidate generation, episode provenance, discriminating observation, and singleton rejection pass the full 369-test suite in 951.141 seconds.
- [x] P5 predictive calibration: chronological Brier/ECE diagnostics pass; semantic-belief outcomes now also have separate source-linked Brier/ECE diagnostics (386-test suite verified below).
- [x] P5 targeted counterevidence search: exact-target sourced challenges and autonomous weak-belief selection pass focused checks; full 366-test suite passes in 744.142 seconds.
- [x] P5 semantic-belief calibration: independent source-linked outcomes yield Brier/ECE; injected write failure removes staged temporary residue and rolls back its checkpoint; 386-test full suite passes in 1,274.275 seconds.

- [x] Full suite after separating verified task progress from effect-prediction accuracy: 334 tests pass in 991.844 seconds; compileall and `git diff --check` pass.
- [x] External inbox contracts execute through the fixed tick path; acceptance failure rolls back workspace changes and the FIFO task queue, and accepted task results do not alter operation-skill task rates.
- [x] Final full suite for external task acceptance integration: 346 tests pass in 1,082.284 seconds.
- [x] Task-success rate requires operation-specific criterion coverage; first measured success remains in the self-model but does not regulate curiosity until a repeated attempt establishes an observed rate change.
- [x] Whole-organism five-tick coverage and ten-tick novelty-floor tests pass after the revised curiosity gate.
- [x] Full suite after experience-aware action selection: 330 tests pass in 870.693 seconds; compileall and `git diff --check` pass.
- [x] All 11 seeded behavior gates pass after action selection changed to least-attempted feasible operations; deterministic tie-breaking and action variety are preserved.
- [x] Full suite after source-grounded claim-span verification: 328 tests pass in 943.013 seconds; compileall and `git diff --check` pass.
- [x] Final `extract_claims` outputs are checked against unchanged PDF/text source bytes; every reported span must resolve exactly to its statement; tampered source triggers zero-residue rollback.
- [x] Full suite after independent filesystem observation verification: 325 tests pass in 906.626 seconds; compileall and `git diff --check` pass.
- [x] Successful final `read`, `list`, `grep`, and `diff` outputs are re-executed against current sandbox state; stale `grep` causes zero-residue rollback.
- [x] Full suite after independent delete/move/mkdir outcome checks: 323 tests pass in 827.628 seconds; compileall and `git diff --check` pass.
- [x] Delete, move, and mkdir results are rechecked against the final sandbox; recreated deleted files, altered move destinations, and removed directories trigger zero-residue tick rollback.
- [x] Full suite after final-action file-content verification: 319 tests pass in 908.313 seconds; compileall and `git diff --check` pass.
- [x] Final `write`, `compose_file`, and `append` operations are independently checked against expected bytes; mutation after execution triggers tick rollback with zero workspace residue.
- [x] Full suite after independent `run_test` re-execution and verifier-input isolation: 316 tests pass in 702.592 seconds; compileall and `git diff --check` pass.
- [x] `run_test` criteria are re-executed against actual sandbox files; changed files fail verification and tick rollback leaves no residue.
- [x] Verifier artifact omits plan steps; `run_test` check DSL is detached from the planner's mutable steps and never includes reasoning.
- [x] Full suite after tick-level file-split verification: 312 tests pass in 745 seconds.
- [x] Focused verifier, tick rollback, and conformance checks: 12 tests pass.
- [x] `split_file` is checked against captured source bytes and independently reread output files; corruption and out-of-sandbox paths fail, and failed task verification rolls back the tick.
- [x] Full suite after detached semantic evidence verification: 308 tests pass in 690 seconds.
- [x] Focused memory, verifier, research, lifecycle, conformance, and capability checks: 32 tests pass.
- [x] Regression test demonstrated that an internally consistent fake fact id passed before the storage-evidence cross-check and fails afterward; contradictory-source claims are rechecked against current stored beliefs.
- [x] Full suite after source-backed research verification: 306 tests pass in 671 seconds; compileall and `git diff --check` pass.
- [x] Paper research is checked against a fixed source/disposition criterion; verifier checks report provenance/count consistency only and does not establish claim truth.
- [x] Full suite after task-specific file verification: 304 tests pass in 588 seconds; compileall and `git diff --check` pass.
- [x] Verifier independently rereads sandboxed file artifacts and checks exact UTF-8 acceptance content; mismatch and sandbox escape tests pass.
- [ ] P0 remains incomplete: external inbox tasks have acceptance predicates, but autonomous goals mostly lack externally grounded specifications and objective value is not measurable here.
- [x] Full suite after empirical world-model integration and refused-capture handling: 301 tests pass in 703 seconds; compileall and `git diff --check` pass.
- [x] Isolated live seed-7 run completed 10 ticks and recorded 41 before/action/after filesystem transitions in episodic memory.
- [x] World-model acceptance tests pass: unknown transitions stay unknown, exact-support distributions expose sample counts and entropy, and simulation replays only observed successors.
- [x] Generated `docs/STATE.md` refreshed from the persistent tick-50 state with the world-model scorecard evidence.
- [x] Full suite after outcome-grounded composition and functional-affect scorecard changes: 292 tests pass.
- [x] Live seed-7 session resumed through tick 50; generated workbench reviews cite observed episode ids, exact prediction/observation counts, failures, and metric limits. This validates artifact generation, not usefulness or external-world understanding.
- [x] Evidence-linked scorecard covers 28 cognitive capabilities with explicit evidence and limits; functional affect is `Emerging`, while subjective emotion, qualia, phenomenal consciousness, and sentience remain `Unknown`.
- [x] Generated `docs/STATE.md` includes the capability evidence table.
- [x] Full suite after scorecard integration: 290 tests pass.
- [x] Full tree imports clean; compileall passes. Stdlib-only except lazy
      `pypdf` extraction.
- [x] Full suite: 287 tests pass.
- [x] Verifier isolation: artifact and criteria only, demonstrated by good/bad
      artifacts under identical criteria.
- [x] Rollback residue tests pass, including persistence failure.
- [x] Seeded deterministic trace test passes.
- [x] Watchdog budget, timeout, and repeated-action tests pass.
- [x] Accelerated 24-hour run: 1,440 ticks, 276 lifecycle rests; all ten final
      gates pass. Hourly sample 1–6 mark subject growth not measurable yet;
      samples 7–24 pass all ten. Report `/tmp/marrow-accelerated11-report.json`.
- [x] Wall-clock run: 5,609 ticks in 90 minutes, 1,086 rests (19.36%), zero
      degraded samples, no failure, all ten behavior checks pass. Report
      `/tmp/marrow-90m-final3-report.json`.
- [x] Post-change 400-tick audit: 21 verbs, mean entropy 3.063935 bits,
      window subject counts 52–122, 74 rests (18.5%), 10/10 gates; raw counts
      in `BEHAVIOR.md`.
- [x] `main.py` starts and ticks; restart restores committed state.

The fixed-seed post-hardening 400-tick audit and preserved before-change
baseline are recorded in `BEHAVIOR.md`. The 90-minute run is needed to assess
longer-run stability and behavior; accelerated time does not replace it.
