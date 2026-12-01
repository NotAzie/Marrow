# MARROW

[![MARROW CI](https://github.com/NotAzie/Marrow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NotAzie/Marrow/actions/workflows/ci.yml)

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
- `pypdf` for PDF extraction and its tests; the rest of the project uses the
  standard library

## Run

Create an environment and install the optional PDF reader:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install pypdf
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

## Supplying an acceptance-tested task

The inbox accepts ordinary messages and optional JSON task envelopes. A task
must include an objective, either an explicit sandbox action sequence or a
reference to an existing learned procedure with bindings, and acceptance
predicates that independently cover every expanded action. For
example, put the following message record in `$MARROW_DATA/inbox.json`:

```json
[
  {
    "id": "in-1",
    "text": "{\"marrow_task\":1,\"id\":\"note-1\",\"objective\":\"Write the requested note\",\"steps\":[{\"op\":\"write\",\"args\":{\"path\":\"note.txt\",\"text\":\"approved text\"}}],\"acceptance\":[{\"kind\":\"file_content\",\"name\":\"note contents match\",\"op\":\"write\",\"path\":\"note.txt\",\"expected\":\"approved text\"}]}",
    "read": false
  }
]
```

MARROW runs one queued task per tick through its normal sandbox, checkpoints,
and rollback path. A task is accepted only when all its actions succeed and its
supplied predicates pass. This verifies the stated acceptance contract; it
does not establish that the objective is worthwhile or that claims in it are
true. Ordinary autonomous goals still use their narrower operation checks.

After two distinct accepted task examples share the same action and argument
structure, MARROW stores a parameterized procedure in
`$MARROW_DATA/self_model.json`. The model description lists its `proc-…` id.
A later task can invoke it with typed bindings and must provide new acceptance
predicates for every expanded step; it follows the same checkpoint and
verification path as explicit steps. The learner only generalizes scalar
argument values within an otherwise identical sequence. It does not infer
semantic preconditions, optimize the routine, or decide when to use it. Invoke
one by replacing the explicit `steps` field with its id and a binding for each
listed slot:

```json
{
  "marrow_task": 1,
  "id": "note-3",
  "objective": "Write a new note using the learned routine",
  "procedure_id": "proc-0123456789abcdef",
  "bindings": {
    "step_1_args_path": "three.txt",
    "step_1_args_text": "third note"
  },
  "acceptance": [{
    "kind": "file_content",
    "name": "third note matches",
    "op": "write",
    "path": "three.txt",
    "expected": "third note"
  }]
}
```

For longer work, an inbox envelope may instead contain an ordered `milestones`
array. Each milestone has a `name`, its own `steps`, and its own `acceptance`
predicates. MARROW queues one milestone per tick and keeps later milestones in
the checkpointed task queue across restarts. Each milestone commits separately;
a failed milestone rolls back its own tick and remains retryable. This is
durable linear sequencing, not autonomous project planning or a judgment that
the overall objective has value.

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
