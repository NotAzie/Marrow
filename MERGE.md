# Merge notes — `marrow-ci-2026-12-21`

**Purpose:** restore `from typing import Any` in `marrow/unified_organism.py` on a branch based on `origin/main`. `origin/main` fails CI because the file uses `dict[str, Any]` without importing `Any` (NameError in the conformance suite on Python 3.12/3.13).

**Risk:** minimal. One import line; no behavior, API, or data changes. `ruff`/compile clean.

**CI:** `MARROW CI` run 50755759904 is green on the import commit: conformance 15/15 on Python 3.12/3.13 and full suite 785 passed / 14 skipped (5m40s). Final-head run 50772643750 is green on `af9ed6a` (merge of `origin/main` @ `47ffefe`), and 50774774579 is green on `b95645e`.

**Sync:** 2026-12-21 — merged `origin/main` @ `47ffefe` ("Compile MARROW monograph PDF and tighten tabularx/code typography") into this branch. This brings `docs/manuscript/main.pdf` (952 KB) and LaTeX typography changes; no application-code changes from `main`.

**Remaining:** merge to `main` after review. `main` stays red until that merge; this workflow does not merge.
