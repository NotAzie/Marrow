# MARROW

[![MARROW CI](https://github.com/NotAzie/Marrow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NotAzie/Marrow/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

MARROW is an experimental, local-first agent architecture. It runs bounded
cycles of goal selection, sandboxed action, verification, rollback, and
persistent record-keeping.

The project treats capability claims as empirical questions: behavior and
limitations matter more than component names or fluent explanations. MARROW
makes no claim of sentience, subjective experience, or consciousness.

## What it does

- Maintains internal state, drives, goals, and persistent records.
- Executes bounded actions inside a path-confined workspace.
- Verifies outcomes and uses checkpoints and rollback around task execution.
- Accepts structured tasks and can reuse narrowly generalized procedures.

These are engineering mechanisms, not evidence that MARROW understands a
sender's intent, chooses worthwhile goals, or has subjective experience. See
the [capability scorecard](marrow/docs/STATE.md) and
[project status](marrow/STATUS.md) for evidence and known limits.

## Quick start

MARROW's runtime uses the Python standard library. Install `pypdf` for PDF
extraction and its tests:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install pypdf
```

Run the test suite:

```sh
.venv/bin/python -m unittest discover -s marrow/tests -t .
```

Start a bounded session with separate data and workspace directories:

```sh
MARROW_DATA="$PWD/marrow/data" \
MARROW_SANDBOX="$PWD/marrow/workspace" \
.venv/bin/python -m marrow.main --ticks 10 --seed 7
```

To keep running until interrupted:

```sh
MARROW_DATA="$PWD/marrow/data" \
MARROW_SANDBOX="$PWD/marrow/workspace" \
.venv/bin/python -m marrow.main --continuous
```

Both storage roots are configurable. Actions are confined to the workspace.
Generate a state summary with `--docs [PATH]`.

## Supplying a task

The inbox accepts ordinary messages and version 1 JSON task envelopes. A task
defines an objective, a sequence of sandbox actions (or a learned procedure),
and acceptance predicates that cover the actions. For example, add this record
to `$MARROW_DATA/inbox.json`:

```json
[
  {
    "id": "in-1",
    "text": "{\"marrow_task\":1,\"id\":\"note-1\",\"objective\":\"Write the requested note\",\"steps\":[{\"op\":\"write\",\"args\":{\"path\":\"note.txt\",\"text\":\"approved text\"}}],\"acceptance\":[{\"kind\":\"file_content\",\"name\":\"note contents match\",\"op\":\"write\",\"path\":\"note.txt\",\"expected\":\"approved text\"}]}",
    "read": false
  }
]
```

MARROW processes queued tasks through its sandbox, checkpoint, and rollback
path. A passing acceptance predicate verifies only the stated condition; it
does not establish that the objective is valuable, safe, or aligned with a
person's intent. The sender supplies the task objective and acceptance tests.

After two accepted examples share an action and argument structure, MARROW can
store a parameterized procedure. Reuse generalizes scalar argument values
within that structure; it does not learn semantic preconditions or decide when
to invoke the procedure. Longer projects can use ordered milestones, which
commit individually and remain retryable after a failed milestone. This is
durable sequencing, not autonomous project planning.

## Verification

Run tests and compile the package from the repository root:

```sh
.venv/bin/python -m unittest discover -s marrow/tests -t .
.venv/bin/python -m compileall -q marrow
```

GitHub Actions runs these checks on Python 3.11 and 3.14. One live arXiv search
test requires network access; the remaining tests are local or use isolated
stores and workspaces.

## Project status and research

MARROW is a research prototype, not a finished cognitive architecture. For
implementation details, evidence, and limitations, see:

- [Status and verification results](marrow/STATUS.md)
- [Capability scorecard](marrow/docs/STATE.md)
- [Research roadmap](marrow/RESEARCH_ROADMAP.md)
- [Problem map](marrow/PROBLEM_MAP.md)
- [Manifest and test procedures](marrow/MANIFEST.md)

## License

Distributed under the MIT License; see [LICENSE](LICENSE).
