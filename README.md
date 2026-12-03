# MARROW

MARROW is a persistent, local-first autonomous cognitive system. It tracks
internal drives, generates goals, acts in a path-confined workspace, records
outcomes, and can rest and resume from saved state. Its design treats autonomy,
memory, self-maintenance, and correction as core system functions.

MARROW is built as a serious systems effort, with capability claims tied to
observable behavior. It does not claim sentience, subjective experience, or
consciousness. See the [capability scorecard](marrow/docs/STATE.md) for current
evidence and limits, and [STATUS](marrow/STATUS.md) for test and soak results.

## Requirements

- Python 3
- `pypdf` for PDF extraction and its tests.
- Optional `scienceworld==1.2.3` for the controlled ScienceWorld environment
  adapter; it requires Java 8 or newer. The core runtime remains standard
  library-only.

## Run

Create an environment and install the optional PDF reader:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install pypdf
```

To run the optional ScienceWorld adapter and its integration tests:

```sh
.venv/bin/python -m pip install -r requirements-scienceworld.txt
```

The adapter exposes explicit task variations, observations, candidate actions,
rewards, task scores, and the simulator's `done` flag; it does not turn `done`
into a success claim. Experience recording is opt-in and appends
external-caller-sourced transitions to MARROW's episodic store for the
existing empirical world model; it does not connect the simulator to the tick
policy or imply autonomous action selection. Use an isolated `MARROW_DATA` root
when collecting experiment data:

```python
from marrow.environments.scienceworld import Episode

with Episode(step_limit=100, record_experience=True) as episode:
    observation = episode.reset("boil", variation=0)
    result = episode.step("look around")
```

Run a bounded session:

```sh
MARROW_DATA="$PWD/marrow/data" \
MARROW_SANDBOX="$PWD/marrow/workspace" \
.venv/bin/python -m marrow.main --ticks 10 --seed 7
```

Run continuously until interrupted:

```sh
MARROW_DATA="$PWD/marrow/data" \
MARROW_SANDBOX="$PWD/marrow/workspace" \
.venv/bin/python -m marrow.main --continuous
```

The data and sandbox roots can be set elsewhere with `MARROW_DATA` and
`MARROW_SANDBOX`. Actions are confined to the sandbox. Generated state
documentation is written with `--docs [PATH]`.

## Supplying a typed file-state task

The inbox accepts ordinary messages and version 2 JSON task envelopes. The
first task adapter is intentionally narrow: one typed exact-file-content goal
and one sandbox `write`, `append`, or `compose_file` action targeting that
file. MARROW generates the verifier predicate from the typed goal; callers
cannot submit a separate acceptance predicate or free-form objective that
could contradict it. For example, put the following record in
`$MARROW_DATA/inbox.json`:

```json
[
  {
    "id": "in-1",
    "text": "{\"marrow_task\":2,\"id\":\"note-1\",\"goal\":{\"kind\":\"file_content\",\"path\":\"note.txt\",\"expected\":\"approved text\"},\"steps\":[{\"op\":\"write\",\"args\":{\"path\":\"note.txt\",\"text\":\"approved text\"}}]}",
    "read": false
  }
]
```

MARROW runs one queued task per tick through its normal sandbox, checkpoints,
and rollback path. `goal_verified` means only that the typed postcondition was
observed. It does not show that MARROW understood free-form intent, judged the
goal worthwhile, or authenticated the sender. Legacy version 1 tasks with
separate objective prose and caller-authored acceptance predicates are rejected.
Ordinary autonomous goals still use their narrower operation checks.

For a bounded catalog-controlled case, the inbox can reference a
code-versioned goal rather than supplying its own:

```json
{
  "marrow_task": 2,
  "id": "alpha-evaluation",
  "evaluator_case": "file-content-alpha-v1",
  "steps": [{
    "op": "write",
    "args": {
      "path": "evaluator-alpha.txt",
      "text": "catalog-controlled alpha\n"
    }
  }]
}
```

The catalog fixes the goal and path; the sender can propose an action but
cannot override the goal or evaluation-authority marker. Catalog cases are
code-versioned in-process fixtures, not a separately isolated evaluator or a
general oracle, and they do not establish human intent or goal value.

After two distinct catalog-verified task examples share the same action and
argument structure, MARROW may store a parameterized procedure. Sender-authored
goals cannot induce procedures. Existing procedures can still be referenced by
later tasks, with every invocation checked against a fresh typed goal:

```json
{
  "marrow_task": 2,
  "id": "note-3",
  "goal": {
    "kind": "file_content",
    "path": "three.txt",
    "expected": "third note"
  },
  "procedure_id": "proc-0123456789abcdef",
  "bindings": {
    "step_1_args_path": "three.txt",
    "step_1_args_text": "third note"
  }
}
```

The learned template only reuses scalar argument structure; it does not infer
semantic preconditions, optimize the routine, or decide when to use it. For
longer work, a version 2 envelope may instead contain an ordered `milestones`
array. Each milestone has a `name`, typed `goal`, and one action. MARROW queues
one milestone per tick; each commits separately and a failed milestone rolls
back its tick while remaining retryable. This is durable linear sequencing,
not autonomous project planning or a judgment that the overall goal has value.

## Verify

From the repository root:

```sh
.venv/bin/python -m unittest discover -s marrow/tests -t .
.venv/bin/python -m compileall -q marrow
```

The behavior and soak procedures are documented in [MARROW's manifest](marrow/MANIFEST.md).

## Project status

The current implementation and recorded verification results are in
[STATUS.md](marrow/STATUS.md). This repository is distributed under the MIT
License; see [LICENSE](LICENSE).
