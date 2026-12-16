# tests/

Skeleton first, implementation second. One module per package in `marrow/`,
one `TestCase` per module under test.

## Run

From the repository root:

```
python3 -m unittest discover -s marrow/tests -t .
```

Stdlib `unittest` only — no pytest. Most tests need no third-party packages;
ScienceWorld integration tests run when the optional dependency is installed.

## What runs today

`test_conformance.py` passes against the tree. It pins the exact signatures from
`docs/architecture/MODULES.md`, checks every module has a contract carrying purpose / signature /
inputs / outputs / failure modes / invariant, and enforces two standing rules:
only `core/rng.py` touches randomness, and only the documented lazy `pypdf` and
ScienceWorld imports are permitted.

Every module has a real body and its tests are enabled: all of `core/`,
`memory/`, `hands/`, `senses/`, `body/`, `cognition/`, `environments/`,
`research/`, `self/` and `comms/`, tested in `test_core.py`, `test_memory.py`, `test_hands.py`,
`test_senses.py`, `test_body.py`, `test_cognition.py`, `test_research.py`,
`test_self.py` and `test_comms.py`. Nothing is skipped for a stub, and
`support.pending` no longer appears in the suite. Optional environment tests
skip only when ScienceWorld is not installed.

`test_capabilities.py` checks the evidence-linked capability scorecard,
including explicit Unknown status for subjective-experience claims.
`test_evaluator_catalog.py` and `test_tasks.py` check detached curated goals,
sender-override rejection, typed task contracts, FIFO queueing, and failure
paths. `test_core.py` checks catalog authority propagation and tick rollback;
the catalog contains only two code-versioned file-content cases and is not an
isolated evaluator service.
`test_world_model.py` checks confined workspace observations plus observable
semantic-store and budget changes, exact-support multi-step branch composition,
unknown probability, branch-cap loss, and walk-forward Brier/ECE forecast
calibration; this remains local digital state with no generalization or causal
counterfactuals. Forecast calibration does not calibrate semantic-belief
confidence.
World-model tests also exercise source-linked competing outcome hypotheses
and reject unsupported singleton partitions; these are observational
associations rather than causal explanations.
`test_research.py` and `test_lifecycle.py` also cover checkpointed targeted
counterevidence searches for low-confidence beliefs; an empty or unreachable
search is explicitly not treated as refutation.
`test_scienceworld.py` checks the optional adapter's observation/action/score
boundary, opt-in episodic/world-model recording, and validates that a
simulator-generated `boil` gold path reaches ScienceWorld's own full score.
This is integration conformance, not evidence that MARROW's policy can solve
the task. Install the pin with
`.venv/bin/python -m pip install -r requirements-scienceworld.txt`; otherwise
these integration tests are skipped.

Tick tests drive a whole cycle, so they need both roots:
`support.temp_dir()` and `support.isolated_store()`.

`senses/papers.py`'s `test_search_returns_arxiv_ids` is the one test that needs
the outside world: it queries `export.arxiv.org` once per run. The other five
papers tests are offline, patching `urlopen`.

The six `extract` tests need `pypdf`, which is not installed for the system
interpreter (PEP 668). Run the suite with the project venv instead:
`.venv/bin/python -m unittest discover -s marrow/tests -t .`. Without pypdf
those tests skip with a message; nothing else changes. `support.isolated_store()` is the data
root and `support.temp_dir()` is the sandbox root; together they are the two
roots a checkpoint snapshots and a rollback reverts. The sleep pass is tested
against a real checkpoint, and the only mocks in the suite force failures that
cannot be produced honestly — a verdict that must fail, a tick timeout of zero
— rather than standing in for a module under test.

Tests that touch a store — memory, `self/`, and anything that drives a tick —
run inside `support.isolated_store()`, so no run leaves records behind.

`test_whole_organism.py` is the one file that is not about a single module: it
lives five ticks end to end and checks the seams — one episode per tick, the
sandbox holding only what was really written, `State.self_model` matching the
store, snapshots staying inside `MAX_CHECKPOINTS`, `docs.render` and
`comms.report.digest` agreeing with the state, a failed tick leaving no residue,
and the next tick still working. It also drives the two paths that leave the
loop: a human message that is perceived once and answered through the durable
outbox, and a sleep pass that turns an episode's claim into a sourced fact —
and then undoes it, facts and episode together, with `hands/rollback.py`.

`behavior/test_patterns.py` runs a seeded 400-work-tick lifecycle trace used
for the before/after windows and checks entropy, typed subject growth, repeated
pairs, measured progress, abandonment, actual rest transitions, recovery,
determinism, and variety.
Every plan also cites one seeded prior episode id as its memory context, but
behavior subject counts include only actual action targets and research
queries/source ids. Goal note paths refine as recorded observations grow and
wrap within 64 cycle slots. Memory review becomes more likely as recorded
experience grows; its claim is the exact observation from a prior tick
episode. `behavior/accelerated_soak.py` samples those checks hourly through
1,440 lifecycle ticks at 60x simulated time. Both use isolated data and
sandbox roots.

Do not weaken an assertion to make a body pass. If a body cannot meet an
assertion, the contract is wrong and changes first.

## Conventions

- Fixtures live in `support.py` and are named after the contract fields they
  fill; they build inputs only, never behavior.
- Every test name states the invariant it checks, e.g.
  `test_dry_run_does_not_mutate_state`.
- Tests never construct a stubbed class with made-up arguments to dodge a
  `NotImplementedError`; they stay skipped until the constructor is real.
- `fixtures/minimal.pdf` is a hand-generated 602-byte one-page PDF (text:
  "Marrow conformance fixture.") used by `research/extract.py` tests. It has not
  been round-tripped through pypdf yet because pypdf is not installed here.
