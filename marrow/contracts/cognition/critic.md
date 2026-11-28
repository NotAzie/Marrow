# cognition/critic.md

**Purpose:** Look back at a finished attempt and note what to do differently.

**Signature:** `review(trace, outcome) -> notes`

**Inputs:** `trace` — the dry-run trace from `cognition/plan.py`; `outcome` — the observed result and the `Verdict` from `cognition/verify.py`.

**Outputs:** `notes` — list of findings, each with `kind` (e.g. `misjudged_effect`, `wasted_step`, `would_fail_again`), `evidence` (trace/outcome ids), and a recommendation string.

**Model:** notes are `{"kind", "evidence", "recommendation"}` dicts, and there are three kinds. `wasted_step` — a trace entry the dry run already flagged (`model: "unknown"`, or `within_sandbox: false`), with the step index as evidence. `misjudged_effect` — an observed effect that differs from that step's `predicted_effect`, with both strings as evidence; observed effects must align one-per-step with the trace or the outcome is malformed. `would_fail_again` — the attempt did not pass, with the basis and the verdict reason as evidence and a recommendation to re-plan rather than replay. A successful attempt whose effects all matched produces `[]`: there is nothing to change. The pass/fail basis is the outcome's `Verdict` when present, otherwise its explicit `ok` bool — an `ok` the caller supplied is evidence, not a guess. `review` reads nothing but its two arguments and returns; it never writes episodic or semantic memory, so persistence stays the caller's call.

**Failure modes:** missing `trace` or `outcome`, a trace that is not an ordered list of dicts, `observed` that does not align one-per-step with the trace (ValueError); an outcome carrying neither an `ok` bool nor a `Verdict` (ValueError — review never guesses pass/fail).

**Invariant:** Never writes memory directly. It returns notes only; anything persisted must be handed to `memory/` or `self/` by the caller, which decides whether to keep it.
