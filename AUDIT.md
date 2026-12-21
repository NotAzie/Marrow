# AUDIT — Marrow

- **Purpose:** Persistent local-first autonomous agent experiment with drives, goal generation, memory, sandboxed actions, and evidence-based behavior tests.
- **Language:** Python
- **Default branch:** `main`
- **Audit branch:** `marrow-ci-2026-12-21` — 5 commits ahead of `main` (import + docs + merge of `origin/main` @ `47ffefe` + final PDF/CI metadata), pushed
- **Last upstream push:** 2026-12-21
- **Size:** 1.7 MB
- **Stars / fork / archived:** 1 / no / no
- **License:** `LICENSE`
- **.gitignore:** yes
- **Tracked files:** 398 (test files: 50)
- **Commits ahead of default:** `b95645e docs(Marrow): record PDF sync and final CI`, `af9ed6a merge: sync origin/main @ 47ffefe`, `9ef7277 docs: align AUDIT.md with CI fix branch`, `0985343 docs: add merge notes`, `bd4debc fix: restore missing typing.Any import`

## Checks run

| Check | Result |
|---|---|
| Conformance | 15/15 OK on Python 3.12 and 3.13 |
| Full suite | CI 785 passed / 14 skipped, OK in 5m40s (run 50755759904); final-head run 50774774579 OK on `b95645e` (14 skipped); 50772643750 green on `af9ed6a` |
| Latest CI on branch | `MARROW CI` final-head run 50774774579 green on `b95645e`; 50772643750 green on `af9ed6a` (merge of `origin/main` @ `47ffefe`) |
| License / .gitignore | `LICENSE` / yes |
| Tracked files | 398 (50 test files) |

## Findings

- **[HIGH]** `marrow/unified_organism.py` used `dict[str, Any]` without importing `Any`; conformance failed on Python 3.12/3.13 with a NameError. Fixed on the audit branch (`bd4debc`).
- **[INFO]** Main remains red until the audit branch is merged; this workflow does not merge.
- **[INFO]** Full suite is green on the branch: 785 passed / 14 skipped in 5m40s; final-head run 50774774579 green on `b95645e` with 14 skipped.
- **[INFO]** Branch includes `origin/main` @ `47ffefe`: `docs/manuscript/main.pdf` (952 KB) and LaTeX typography changes; no application-code changes from `main`.
- **[INFO]** No license, gitignore, tracked-artifact, or secret findings beyond the import defect.
- **[INFO]** Duplicate collision branch and optional-import probes are intentional; no new functional regression.

## State

### Works
- Persistent local-first agent: drives, goals, memory, sandboxed actions, behavior tests; full suite green on the branch.
- Compiled monograph PDF present in `docs/manuscript/main.pdf` (952 KB) after syncing with `origin/main` @ `47ffefe`.
- Conformance 15/15 on both supported Python versions.

### Broken / half-built
- No functional defect. `main` is red until this branch is merged.

### Dead
- None archived.

### Evidence / scope
- Branch, commit, and CI data are from `git`, GitHub Actions, and `journal/2026-12-21.md`; this is an automated audit, not a line-by-line code review.
- No merge to `main`, no force-push, and no repo/branch deletion were performed.

## Highest-value next step

- Merge `marrow-ci-2026-12-21` after review; `main` turns green on the import fix.
