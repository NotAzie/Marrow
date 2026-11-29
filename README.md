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
