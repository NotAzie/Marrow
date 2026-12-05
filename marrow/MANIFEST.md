# MANIFEST

ROOT: `./marrow`
Status: Package modules are implemented against contracts; current behavior
and soak results are in `STATUS.md` and `BEHAVIOR.md`. See `BUILD_LOG.md`,
`DECISIONS.md`, and `FAILURES.md` beside this file.

**Rule: read the contract before the body.**
`contracts/` mirrors the module tree one-to-one. Before reading or writing any
module, read the matching contract file. If code and contract disagree, the
contract is the source of truth and the code is wrong.

## Tree

```
marrow/
├── MANIFEST.md
├── IMPLEMENTATION_PHASES.md staged P1/P2 ScienceWorld implementation and gates
├── STATUS.md            module table, definition-of-done ticks
├── BUILD_LOG.md         append-only record of what landed and why
├── DECISIONS.md         choices, rejected alternatives, reasons
├── FAILURES.md          every fault, its cause, the change that prevents it
├── BEHAVIOR.md          seeded before/after behavior measurements
├── PROBLEM_MAP.md       audited P0–P15 gaps, dependencies, and regression risks
├── RESEARCH_ROADMAP.md  state-of-the-art survey and MARROW-specific hypotheses for P0–P15
├── INTEGRATION_MAP.md  capability decomposition, reusable implementations, composition seams, and coverage estimates for P0–P15
├── PHASE0_FOUNDATIONS.md open-ended foundations graph, implementation register, and unresolved frontiers
├── __init__.py
├── config.py            settings
├── storage.py           shared durable filesystem writes
├── main.py              main
├── core/
│   ├── __init__.py
│   ├── state.py          State(drives, memory_ref, self_model, goal_queue, tick, seed)
│   ├── drives.py         decay, satisfy, affect, demote_stalled
│   ├── rng.py            Rng(seed): choice, pick, float, weighted
│   ├── tick.py           run_tick
│   └── clock.py          now, elapsed
├── memory/
│   ├── __init__.py
│   ├── episodic.py       append, tail, range
│   ├── semantic.py       write, get, query, contains, prune, fingerprint
│   ├── consolidate.py    sleep_pass
│   ├── index.py          build, lookup
│   └── sqlite_store.py   SQLite WAL + FTS5 indexed cognitive store and snapshot/restore
├── envs/
│   ├── __init__.py
│   ├── base.py           ConsequentialEnv Gymnasium seam with detached verification
│   ├── causal_lab.py     CausalLabEnv with confounders, regime shifts, and irreversible hazards
│   ├── scienceworld_env.py  factored ScienceWorld ConsequentialEnv wrapper
│   ├── code_arena.py     CodeArenaEnv with isolated workspace and hidden locked test suites
│   ├── catalyst_lab.py   CatalystLabEnv unseen synthesis lab with zero verb/attr overlap
│   └── social_arena.py   SocialArenaEnv multi-informant testimony and deception arena
├── epistemic/
│   ├── __init__.py
│   ├── hypotheses.py     factored predictive hypotheses with prequential scoring & abstention
│   ├── abstraction.py    prequential MDL state abstraction, kernel baseline, skill induction
│   ├── causal.py         interventional ATE causal identification & Z3 safety verification
│   ├── counterfactual.py Pearl abduction-action-prediction structural counterfactuals
│   ├── text_grounding.py relational English command parsing & goal-role lifting
│   ├── beliefs_v2.py     hierarchical Bayesian belief, Phi-collusion & exact BOCPD trust engine
│   ├── planner.py        EPCP planner with shrinkage-gated EIG & Thompson comparator
│   ├── unified_world.py  UnifiedWorldModel operator-delta, Markov-blanket MI & CMH+Z3 model
│   ├── unified_planner.py UnifiedActiveInferencePlanner 2-step belief-space EFE planner
│   ├── organism.py       persistent unified/EPCP CognitiveOrganism orchestrator
│   └── self_improve.py   transactional SelfImprovementEngine gated on locked external suites
├── cognition/
│   ├── __init__.py
│   ├── evaluator_catalog.py resolve code-versioned task goals
│   ├── goals.py          generate, score, queue
│   ├── plan.py           expand, dry_run
│   ├── verify.py         Verdict(pass, reason), check
│   ├── critic.py         review
│   ├── world_model.py    capture, observe, predict, simulate, rollout, calibrate, hypothesize, evaluate_hypothesis
│   └── tasks.py          parse/queue typed file-state goals, milestones, and learned procedures
├── environments/
│   ├── __init__.py
│   ├── scienceworld.py   optional adapter and opt-in episodic/world-model bridge
│   ├── benchmark.py      task-aware manifests, random controls, paired comparisons
│   └── scienceworld_pilot.py  exploratory benchmark-only heuristic baseline
├── senses/
│   ├── __init__.py
│   ├── fs.py             list, read, stat
│   ├── web.py            fetch
│   ├── papers.py         search, search_page, fetch
│   └── user.py           pending, reply
├── hands/
│   ├── __init__.py
│   ├── exec.py           run
│   ├── sandbox.py        confine, allow
│   ├── checkpoint.py     save, restore, list
│   └── rollback.py       undo
├── body/
│   ├── __init__.py
│   ├── watchdog.py       arm, trip
│   ├── budget.py         spend, remaining, replenish
│   ├── lifecycle.py      advance, rest
│   └── health.py         sample, degraded
├── self/
│   ├── __init__.py
│   ├── model.py          update, describe, procedures
│   ├── narrative.py      append, read_recent
│   ├── journal.py        write
│   ├── docs.py           render
│   └── capabilities.py   scorecard, render, main
├── research/
│   ├── __init__.py
│   ├── explore.py       next_question, read, challenge
│   ├── extract.py        text, claims
│   ├── beliefs.py        assert_, contradict, resolve, calibration
│   └── drrn/             isolated legacy benchmark runtime; not app dependencies
├── comms/
│   ├── __init__.py
│   └── report.py         digest
├── contracts/            one .md per module, same relative path
│   ├── storage.md
│   ├── core/{state,drives,rng,tick,clock}.md
│   ├── memory/{episodic,semantic,consolidate,index,sqlite_store}.md
│   ├── envs/{base,causal_lab,scienceworld_env,code_arena,social_arena}.md
│   ├── epistemic/{hypotheses,abstraction,causal,counterfactual,text_grounding,beliefs_v2,planner,organism,self_improve}.md
│   ├── cognition/{goals,plan,verify,evaluator_catalog,critic,world_model,tasks}.md
│   ├── environments/{scienceworld,benchmark,scienceworld_pilot}.md
│   ├── senses/{fs,web,papers,user}.md
│   ├── hands/{exec,sandbox,checkpoint,rollback}.md
│   ├── body/{watchdog,budget,lifecycle,health}.md
│   ├── self/{model,narrative,journal,docs,capabilities}.md
│   ├── research/{explore,extract,beliefs}.md
│   └── comms/report.md
└── tests/
    ├── __init__.py
    ├── README.md
    ├── support.py        fixtures, skip marker, reference values
    ├── test_conformance.py   signatures, contracts, stdlib-only, rng funnel
    ├── test_core.py      State, drives, Rng, tick, clock
    ├── test_evaluator_catalog.py code-versioned task-evaluation goals
    ├── test_memory.py    episodic, semantic, consolidate, index
    ├── test_cognition.py goals, plan, verify, critic
    ├── test_world_model.py empirical sandbox transitions and simulation
    ├── test_scienceworld.py optional adapter and baseline evaluation
    ├── test_scienceworld_pilot.py benchmark-only heuristic checks
    ├── test_senses.py    fs, web, papers, user
    ├── test_hands.py     exec, sandbox, checkpoint, rollback
    ├── test_body.py      watchdog, budget, health
    ├── test_lifecycle.py checkpointed wake and rest
    ├── test_self.py      model, narrative, journal, docs
    ├── test_capabilities.py evidence-linked capability scorecard
    ├── test_research.py  extract, beliefs, autonomous paper exploration
    ├── test_comms.py     report
    ├── test_whole_organism.py  several ticks end to end, across modules
    ├── test_entry.py     config, main
    ├── test_epistemic_architecture.py  SQLite rollback, consequential arenas, and EPCP cognition
    ├── fixtures/minimal.pdf   602-byte one-page PDF for extract tests
    └── behavior/
        ├── test_patterns.py       ten seeded behavior gates
        └── accelerated_soak.py    accelerated 24-hour run and hourly samples
```

Outside the package: `soak.py` (wall-clock soak harness, repository root) and
`docs/STATE.md` (generated by `python -m marrow.main --docs docs/STATE.md`;
never hand-edited; includes the capability evidence table). The standalone
scorecard can be generated with `python -m marrow.self.capabilities [PATH]`.

Each contract contains: purpose, signature, inputs, outputs, failure modes,
and the one invariant the module must not break.

## Dependency order

Build and review in this order. A layer depends only on strictly lower layers,
except `core/tick.py`, which orchestrates everything and is last.

| Layer | Modules | Depends on |
|---|---|---|
| 0 | `core/clock.py`, `core/rng.py`, `self/model.py`, `storage.py` | stdlib only |
| 1 | `core/drives.py` (pure), `core/state.py` | layer 0 |
| 2 | `memory/episodic.py` (clock), `memory/semantic.py`, `memory/index.py` | layer 0–1 |
| 3 | `hands/sandbox.py`, `hands/checkpoint.py` (state), `body/budget.py`, `body/health.py` | layers 1–2 |
| 4 | `hands/rollback.py`, `body/watchdog.py` (budget, health), `memory/consolidate.py` (needs a checkpoint id) | layers 1–3 |
| 5 | `cognition/goals.py` (state, drives, rng), `cognition/plan.py`, `cognition/verify.py` (independent), `cognition/tasks.py` (verify, sandbox, self-model procedure registry) | layers 0–4 |
| 6 | `cognition/critic.py` | plan trace, verify verdict |
| 7 | `hands/exec.py` (sandbox, checkpoint, rollback), `senses/fs.py` (sandbox), `senses/web.py`, `senses/papers.py`, `senses/user.py` | layers 0–6 |
| 8 | `research/extract.py` (pypdf, papers), `research/beliefs.py` (semantic, checkpoint, rollback), `research/explore.py` (papers, beliefs, episodic), `research/social.py` (stdlib-only evidence store), `cognition/world_model.py` (sandbox, episodic, semantic, budget), `environments/benchmark.py` (seeded weak-control benchmark), `environments/scienceworld_pilot.py` (optional heuristic benchmark; adapter and core RNG) | layers 2–7 |
| 9 | `self/narrative.py`, `self/journal.py`, `self/capabilities.py`, `self/docs.py`, `self/improvement.py` (proposal-only stdlib store) | layers 1–8 |
| 10 | `comms/report.py` (state, read-only) | layers 1–9 |
| 11 | `core/tick.py` | all of the above |
| 12 | `body/lifecycle.py` | tick, checkpoint, budget, consolidation, self record |

Why this order: time, randomness, and the stdlib self-model store first because
these primitives have no package dependencies; state and memory before anything that reads or checkpoints them;
safety (sandbox, checkpoint, budget, watchdog) before any module that can act;
cognition before hands, so plans exist before execution; narrative self-recording and comms last because they describe what already happened. Procedure resolution reads the self-model store without creating a dependency cycle. The sleep pass sits after
`hands/checkpoint.py`, not with the other memory modules, because its contract
gates it on an available checkpoint id. The lifecycle is above the tick in the
dependency graph: it coordinates budget and rest without changing the tick's
fixed nine-stage order.

The tick order inside `core/tick.py` is fixed and not part of this build order:
perceive, appraise, plan, dry_run, act, observe, verify, commit_or_rollback, log.
Never reordered.

## Deps

- Python standard library for the core runtime; `requirements-cognitive.txt` pins `numpy`, `scipy`, `z3-solver`, `gymnasium`, `networkx`, and `pypdf` for the `envs/` and `epistemic/` cognitive stack.
- `pypdf` — required by `research/extract.py` only. Imported inside `text()`,
  never at module import time. Without it, the six `extract` tests are skipped.
- Optional `scienceworld==1.2.3` — required by `environments/scienceworld.py`
  and its benchmark-only pilot; imported when an `Episode` is constructed.
  It runs the Apache-2.0 ScienceWorld simulator in a Java process and needs
  Java 8 or newer. Install the pinned optional benchmark with
  `.venv/bin/pip install -r requirements-scienceworld.txt`; its integration
  tests skip when it is absent.
- Core legacy modules remain stdlib-only (`test_conformance.py`), while `envs/` and `epistemic/` permit only explicitly registered scientific dependencies (`gymnasium`, `z3`, `scipy`, `networkx`). Randomness remains funneled through `core/rng.py`.
- Runtime data, not source: memory stores and checkpoints live in
  `marrow/data/` (`state.json`, `episodic.jsonl`, `semantic.json`, `inbox.json`,
  `outbox.jsonl`, `budget.json`, `vitals.json`, `checkpoints/cp-<n>.json` and
  the shared bytes under `checkpoints/blobs/<sha256>` and the checkpointed
  external task/project queue `tasks.json`); the paths are overridable with
  `MARROW_DATA`. Every file `hands/exec.py` writes lives under
  `marrow/workspace/`, overridable with `MARROW_SANDBOX`. Tests point both at
  temp dirs via `support.isolated_store()` and `support.temp_dir()`, so nothing
  durable leaks between runs. Those two roots are the unit of rollback: a
  checkpoint snapshots both, and `hands/rollback.py` reverts both.
- Snapshots are bounded: ordinary file bytes are stored once per distinct
  version under `checkpoints/blobs/<sha256>` and referenced by `{sha256, size}`;
  the append-only episodic, journal, and narrative logs store byte offsets only.
  `hands/checkpoint.py` keeps at most `MAX_CHECKPOINTS` (20) manifests by
  evicting the oldest on each `save`; an indexed blob reference count reclaims
  bytes on eviction and a full sweep runs after root changes and rollback.
  Unchanged files cost nothing per snapshot, and an evicted id raises `KeyError`
  in `restore` and `rollback.undo` rather than reverting half a history.

## Implementation status

All 45 package modules have full bodies. Hardening gates cover action and
subject variety, seeded replay, loop bounds, goal lifecycle, rest, and watchdog
recovery. `MARROW_DT_MULTIPLIER` defaults to 1; the accelerated harness sets it
to 60 and samples all ten gates every 60 work ticks. Current runs and module
test status are in `STATUS.md` and `BEHAVIOR.md`.

Signature spellings forced by Python, recorded so implementation does not
silently diverge:

- `research/beliefs.py` — the contract name `assert` is a reserved word, so the
  stub is `assert_(claim, source, confidence)`. The contract keeps the name
  `assert` and states the mapping explicitly.
- `cognition/verify.py` — `Verdict(pass, reason)`; `pass` is reserved, so both
  the parameter and the attribute are spelled `pass_`. The contract keeps the
  logical field name `pass` and records the mapping.
- `senses/fs.py` `list` and `hands/checkpoint.py` `list` shadow the builtin
  inside their own modules, as specified. Callers use `module.list`.
- `core/rng.py` method parameters were not given in the module list; they are
  fixed in `contracts/core/rng.md` as: `choice(seq)`, `pick(seq)`,
  `float(lo=0.0, hi=1.0)`, `weighted(items, weights)`.

## Conformance check

```
cd marrow
python3 -m compileall -q .
python3 -c "import marrow, marrow.core.tick, marrow.comms.report"
```

A module that cannot be imported, or that carries logic, fails conformance.

## Tests

Stdlib `unittest` only, run from the repository root:

```
python3 -m unittest discover -s marrow/tests -t .
```

`tests/test_conformance.py` runs and passes: it pins the signatures above,
requires every module to have a contract with all six sections, forbids any
non-stdlib import except the lazy `pypdf` and optional ScienceWorld adapters,
and keeps randomness inside `core/rng.py`.

The tests run against real bodies: state round-trip and rejection of
non-JSON fields, drive purity and clamping, seeded `Rng` determinism and
weighting, clock monotonicity, append-only episodic history that cannot be
rewritten through returned values, semantic facts that cannot exist without a
source id, an index that survives being thrown away and rebuilt, a sleep pass
that refuses to write anything without a checkpoint, a checkpoint that restores
its state exactly and keeps only its newest twenty snapshots (evicting the
oldest so a long run stays bounded, and failing loudly on an evicted id), a rollback that removes what was written after it or raises
instead of claiming success, a sandbox that refuses `..`, symlink and absolute
escapes, an executor that checkpoints before every mutation, reports
created/updated/unchanged files truthfully, and refuses a denied op without
creating a checkpoint, a filesystem sense that reads only inside the
sandbox and never writes, a user channel whose inbox can be read exactly once
and whose replies are durable before their id is returned, a budget that stops
hard at zero and refills only during checkpointed rest, health sampling that
reports None rather than a number it does not have, a watchdog where budget,
timeout and repeated-action conditions reach the shared stop path and a repeat
trip returns the same record, and goal scoring
that is exactly `progress * reversibility / cost`, winner-take-most scheduling
with a bounded novelty floor, checkpointed local actions, plans that stay
inside the sandbox, source-grounded assertions, prediction accuracy and
learning-progress homeostasis, and a self-model that reports its weakest
tested action, verdicts that report every failed
criterion instead of raising or quietly passing, and reviews that name the
wasted step, the misjudged effect, or the reason a replay would fail again, and
web fetches that refuse a bad scheme, an oversized URL, an over-cap body or a
non-text content type before anything is returned, a PDF fixture that really parses
into text whose every claim span slices back to its statement, beliefs that cannot be
stored without a source and whose contradiction check never deletes anything,
an arXiv client that refuses a bad id and an early second request without
sending either, and a tick loop that runs all nine stages, advances by exactly
one, logs one episode, rolls back a tick that fails verification, and refuses
to run a stopped organism.

`self/` also has its own stores, so journals and narrative entries live under
`$MARROW_DATA` beside memory: `journal.jsonl`, `narrative.jsonl` and
`self_model.json`.

`main.py` is the entry point: `python -m marrow.main --ticks 10 --seed 7` runs
the organism, records one journal entry and one narrative line per tick, and
prints the digest (`--json` for a summary). `--continuous` keeps it waking until
interrupted; `--interval` controls time between transitions, and low budget
causes a checkpointed rest transition. `--docs PATH` writes `self/docs.render`
of the final state atomically. The full state is restored from the durable
state file, so restarts resume the same organism.

`soak.py` at the repository root runs the lifecycle until a wall-clock budget
(default 24 h), checks invariants every transition and reports whether it
collapsed, including rest counts and storage use. The accelerated harness is
`python -m marrow.tests.behavior.accelerated_soak REPORT.json`; it runs 1,440
work ticks at a 60x time multiplier and samples ten gates hourly-equivalent.

`self/model.py` is folded in by the tick's `log` stage, so the model describes
real wakes rather than only what a caller chose to report, and the dict it
returns becomes the successor's `State.self_model` — the state mirrors the
store instead of holding a stale copy, while a failed tick leaves the store and
the state alone. The docs and the digest stay pure reads: `render` and `digest`
write nothing anywhere, and the digest keeps no memory of the previous digest
because that would mean a write.

`pypdf` and ScienceWorld are the only optional non-stdlib dependencies and are
imported lazily by their adapters. The venv test run reports zero skips when
both are installed. See `STATUS.md` for the latest count and unfinished work.
