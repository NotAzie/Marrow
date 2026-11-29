# self/capabilities.md

**Purpose:** Publish a reproducible, evidence-linked scorecard of MARROW's demonstrated cognitive functions and their limits.

**Signature:** `scorecard() -> list[dict]`, `render() -> str`, `main(argv=None) -> int`

**Inputs:** No runtime inputs. Evidence is the checked-in catalog and its cited tests or implementation. Output path is a CLI argument; default is `docs/CAPABILITIES.md`.

**Outputs:** `scorecard` returns fresh JSON-native records with `name`, `status`, `evidence`, and `limit`. `render` returns deterministic Markdown. `main` writes the rendered report as UTF-8 and returns zero.

**Failure modes:** Invalid catalog records raise `ValueError`; an unwritable output path propagates `OSError`.

**Model:** Status is one of `Absent`, `Emerging`, `Functional`, `Robust`, or `Unknown`. `Robust` requires a repeated long-run test or soak; `Functional` requires direct behavioral tests; `Emerging` means a partial mechanism has tests; `Absent` means the mechanism has no implementation; `Unknown` means the evidence cannot support either presence or absence. The catalog never upgrades itself from narrative or test counts. Each row states its evidence and limit, and philosophical claims about subjective experience remain Unknown.

**Invariant:** Never claim an unmeasured capability. Missing evidence is Unknown unless the implementation itself establishes absence. No status implies phenomenal consciousness, qualia, sentience, or subjective experience.
