# ScienceWorld policy implementation phases

This sequence follows the P1/P2 research gate in
[`RESEARCH_ROADMAP.md`](./RESEARCH_ROADMAP.md). It separates evaluator
plumbing, reproduced baselines, MARROW-owned mechanisms, and confirmatory
evaluation. Passing an engineering phase does not establish a cognitive
capability.

## Phase 0 — Research and task selection

**Status: Complete for the next bounded study.**

- Select `test-conductivity-of-unknown-substances` as the candidate task.
- Read the ScienceWorld paper, task catalog, pinned split implementation, and
  DRRN reference; record licensing, runtime, task and evaluator limitations.
- Confirm only task metadata from the installed ScienceWorld 1.2.3 API.
- Keep all episodes, observations, gold paths, development outcomes, and test
  outcomes unobserved before protocol freeze.

Evidence and limits are in the P1/P2 research card in
[`RESEARCH_ROADMAP.md`](./RESEARCH_ROADMAP.md). The task/split metadata
fingerprint recorded there is not a policy or data fingerprint.

## Phase 1 — Task-aware benchmark manifest

**Status: Complete.**

- Read each selected task's official split from the pinned adapter, not the
  fixed 30-variation helper.
- Validate split types, uniqueness, disjointness, coverage, version, seed list,
  and step cap; fingerprint the canonical manifest.
- Add unit and simulator metadata-only integration tests. The manifest query
  does not reset or step an episode; no observations, actions, gold paths, or
  outcomes were inspected.

**Exit evidence:** malformed, overlapping, unordered, duplicate, and
incomplete splits are rejected; changing task, version, split, seeds, or step
cap changes the fingerprint. The selected task's installed 1.2.3 API returns
the expected 300/150/150 partitions. Targeted benchmark and conformance tests
pass; see `STATUS.md`.

## Phase 2 — Isolated reference-baseline reproduction

**Status: In progress; isolated runtime, patched source, deterministic seed protocol, fixed development manifest, and bounded train-only smokes verified. Protocol v1 ended in a recorded Docker OOM; v2 and v3 were stopped without evaluation. User-directed v4 training is running for 1,000 steps per worker; its full final development evaluation is pending.**

- A digest-pinned, disposable Python 3.8.20 / Java 17 CPU container now
  installs the reference's core dependencies from a Python 3.8 hash lock,
  including PyTorch 1.8.1+cpu, SentencePiece 0.1.91, and ScienceWorld 1.2.3.
  Keep all legacy dependencies out of MARROW's runtime.
- The metadata-only container preflight passes and confirms the 300/150/150
  task split. It confirms the selected task is index 28; the historical
  reference index 10 resolves to `grow-fruit`.
- Audit the reference's action/task mapping, split selection, seed control,
  training budget, checkpoint selection, and evaluation aggregation.
- Correct the evaluation-mean logging defect transparently in the
  reproduction harness and retain per-episode records. Source audit confirms
  the routine already returns all episode scores, and the training loop does
  not select checkpoints by evaluation score; periodic saves are independent
  of that logging defect.
- **Task-index audit found version drift:** the reference README's task index
  10 maps to `test-conductivity-of-unknown-substances` in its historical list,
  but pinned ScienceWorld 1.2.3 maps index 10 to `grow-fruit` and the selected
  task to index 28. Never reuse the README's numeric index blindly; add a
  task-name assertion before any run.
- **API audit found further incompatibilities:** pinned DRRN calls
  `ScienceWorldEnv` with four positional arguments, but 1.2.3 accepts three;
  it calls `resetWithVariation` and `shutdown`, which are absent from 1.2.3.
  The version-specific `drrn_compat.py` wrapper covers those legacy entry
  points. `compatibility.patch` wires it into the pinned source and requires
  an explicit task name/index match. The patch applies to the pinned commit,
  modified source files compile, and mocked adapter/task-guard tests pass.
  Real variation reset and one-step operation now pass on two independent
  instances and two vector workers; long-duration reliability is unverified.
- The original requirements leave several versions open. A Python 3.8
  x86-64 transitive hash lock now pins the installed graph, including
  ScienceWorld 1.2.3, Py4J, and PyYAML.
- The source patch now seeds Python, NumPy, PyTorch, replay sampling, and each
  worker independently; training variation choice uses Python's seeded RNG
  over the official training list. This does not claim bitwise determinism
  across hardware or Java/runtime changes.
- `evaluation_variations.json` records the complete ordered development split.
  The patched trainer validates it against ScienceWorld metadata, permits only
  development evaluation, runs it once at the final training step, and logs
  the mean over all per-episode scores. It writes one structured row per
  variation plus predeclared summary metrics, and enforces the 100-step
  evaluation cap. The ScienceWorld 1.2.3 adapter accounts for its
  `moves > envStepLimit` termination condition; a train-only two-action check
  confirmed an exact cap.
- The primary paper reports eight workers at 100,000 steps per worker and five
  seeds; its Appendix C gives a 100,000-entry replay buffer and priority
  fraction 0.50. The pinned checkout puts every transition in the
  non-prioritized buffer, so a 0.50 fraction samples only half-sized batches.
  The exploratory protocol transparently uses the source default 0.0 rather
  than inventing a priority-labeling rule. It also uses 10,000 steps per
  worker and one seed, and therefore is not a paper reproduction.
- `research/drrn/pilot_protocol.json` preregistered seed `20261202`, eight
  workers, the full 150-variation development evaluation once at the final
  step, primary and secondary outcomes, test-set exclusion, and bounded
  container resources. Docker recorded an OOM at the 5 GiB hard memory limit
  after 1,107 seconds; the last buffered marker was entry into step 64, not a
  verified completed step. No checkpoint or evaluation was produced.
- `research/drrn/pilot_protocol_v2.json` versions the response before a
  manual rerun: same code, seed, eight workers, 10,000 steps per worker,
  training settings, and final development evaluation; only the Docker
  memory ceiling increases to 7 GiB (9 GiB including swap). The incomplete
  v1 state was discarded; v2 ran with the amended cap but showed only 131
  buffered step-entry markers after 1,306 seconds, with no checkpoint or
  evaluation. At the user's direction to preserve the step target, v2 was
  stopped before its fixed 12-hour timeout.
- `research/drrn/pilot_protocol_v3.json` freezes the user-authorized 36-hour
  wall-time limit before a clean restart. It changes no scientific settings
  or container CPU/memory caps from v2. V3 reached step-entry marker 1,496
  after 11,666 training-runtime seconds, without a checkpoint or evaluation;
  it was then stopped at the user's request to shorten the pilot. That partial
  state is excluded from all evaluation.
- `research/drrn/pilot_protocol_v4.json` freezes 1,000 steps per worker
  (8,000 total), the same seed and training settings, and the complete 150-item
  development evaluation once at the final step. It restarts from
  initialization; all partial states are discarded. The v4 run is active;
  final development evaluation is pending, and the test split stays unopened.
- Two-instance adapter, two-worker vector, and untrained DRRN/tokenizer action
  smokes passed on training data only. They are engineering checks, not
  baseline training or benchmark evaluation; see `research/drrn/README.md`.
- The result writer, twelve adapter/helper tests, four mocked source tests,
  clean pinned-source patch application, and legacy trainer import all pass.
  V1 failed by OOM, and v2/v3 were intentionally stopped, all without
  evaluation. V4 training is active; final development evaluation is pending,
  and test variations remain unopened.
- Do not inspect the task test split. Development results are permitted only
  once after the frozen pilot completes; they do not authorize a capability
  claim.

**Exit:** independent reproduction report includes exact source commit,
dependency lock, runtime/JVM, training budget, seeds, per-episode records,
and agreement checks for split/evaluator behavior. The current isolated
runtime preflight is necessary setup evidence, not a compatible DRRN baseline.

## Phase 3 — MARROW policy hypothesis and composition design

**Status: Pending Phase 2.**

- Specify what checked-in MARROW mechanism owns action selection; operation
  success counters alone do not define a contextual policy over natural
  language actions.
- State a falsifiable hypothesis, strongest task-matched baseline, mechanism,
  uncertainty/provenance, failure behavior, and why reuse is insufficient.
- Define a narrow policy interface receiving task description, observation,
  and current legal actions only, returning a listed action and version/source
  record. No reward, score, `done`, test data, or non-train gold paths enter
  selection.

**Exit:** reviewed research card and preregistration approved before any new
policy implementation.

## Phase 4 — MARROW-owned policy integration

**Status: Not started.**

- Implement only the approved MARROW-specific adapter/mechanism; reuse the
  environment, task scorer, replay/evaluation tools, and mature policy code
  where compatibility and licensing allow.
- Add unit, integration, invalid-action, leakage, repeatability, failure,
  resource, and action-source provenance tests.
- Keep the candidate isolated from normal MARROW runtime and do not write
  benchmark episodes to shared stores by default.

**Exit:** policy ownership is verifiable from traces, the policy cannot read
  prohibited evaluator/split data, and all engineering gates pass.

## Phase 5 — Frozen exploratory evaluation

**Status: Not started; the selected task's episodes remain unopened.**

- Freeze code, environment version, task-specific manifest, training data,
  policy/checkpoint, controls, seeds, metrics, and decision thresholds.
- Use training only for learning; development only for declared choices; open
  the official test set once after freeze.
- Compare against paired Random-Valid, train-only demonstration retrieval,
  and reproduced DRRN if feasible. Treat variation as the sampling unit and
  seeds as repeated stochastic runs.
- Report full-score success, score distribution, completion, truncation,
  invalid actions, fallback, resource failures, uncertainty, and all paired
  outcomes. Require improvement on the predeclared primary outcome without
  worsening safety/completion.

**Exit:** complete reproducible report, including null/negative outcomes.
Because the user has not authorized a cognitive claim, report only bounded
benchmark behavior; update capability status only with repeated independent
evidence and explicit limits.

## Phase 6 — Replication and transfer

**Status: Not started.**

- Replicate on a second task/domain such as `grow-fruit` under a separately
  locked protocol.
- Test transfer, task-distribution shift, shuffled/outcome-corrupted evidence,
  ablations, and long-duration behavior.
- Do not reuse exposed test data for confirmation and do not interpret a
  benchmark score as general cognition or real-world competence.

**Exit:** independent replication and adversarial evidence justify a bounded
capability claim; otherwise retain `Emerging` or `Unknown` and document the
negative result.
