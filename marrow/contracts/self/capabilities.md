# self/capabilities.md

**Purpose:** Publish a reproducible, evidence-linked scorecard of MARROW's demonstrated cognitive functions and their limits.

**Signature:** `scorecard() -> list[dict]`, `render() -> str`, `main(argv=None) -> int`

**Inputs:** No runtime inputs. Evidence is the checked-in catalog and its cited tests or implementation. Output path is a CLI argument; default is `docs/CAPABILITIES.md`.

**Outputs:** `scorecard` returns fresh JSON-native records with `name`, `status`, `evidence`, and `limit`. `render` returns deterministic Markdown. `main` atomically writes the rendered report as UTF-8, syncing the staged file and parent directory, and returns zero.

**Failure modes:** Invalid catalog records raise `ValueError`; an unwritable output path propagates `OSError`.

**Model:** Status is one of `Absent`, `Emerging`, `Functional`, `Robust`, or `Unknown`. `Robust` requires repeated long-run behavioral evidence; `Functional` requires direct behavioral tests; `Emerging` means a partial mechanism has bounded tests; `Absent` means the implementation establishes that the mechanism is missing; `Unknown` means the evidence cannot support either presence or absence. The catalog never upgrades itself from narrative, test counts, action variety, or benchmark scores alone. Each row states direct evidence and limits. Include functional analogues and their boundaries for every major capability under investigation, while keeping phenomenal consciousness, qualia, sentience, subjective experience, and metaphysical free will Unknown and unclaimed.

**Invariant:** Never claim an unmeasured capability. Missing evidence is Unknown unless the implementation itself establishes absence. Update the scorecard when capabilities or evidence change; keep rows tied to repeatable behavior and explicitly record counterevidence. No status implies phenomenal consciousness, qualia, sentience, or subjective experience.
