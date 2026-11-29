# self/docs.md

**Purpose:** Produce the organism's documentation from its live state.

**Signature:** `render(state) -> md`

**Inputs:** `state` — a `core/state.py` `State`.

**Outputs:** `md` — a complete Markdown document describing the organism at that state: drives, goals, what it knows about itself, recent narration, and the checked-in evidence-linked capability scorecard.

**Failure modes:** state missing required fields (ValueError); state that is not JSON-native (ValueError); a queued goal missing one of the fields the goal line prints (ValueError). `render` opens no output path of its own, so OSError here is only a caller's problem: whoever writes the returned text owns atomicity and leaves the existing doc intact.

**Model:** sections are `Drives` (sorted table), `Goals` (one line per queued goal with id, rationale, progress, reversibility, cost and last-progress tick), `Self-model` (`state.self_model` as sorted JSON, or an explicit "no model" line), `Narration` (the newest entries from `self/narrative.py`, or an explicit "no narration yet" line naming `state.memory_ref`), and `Capability evidence` (the deterministic catalog from `self/capabilities.py`, with status, evidence, and limits). The capability catalog does not infer status from narration. Numbers are formatted, not invented: the document carries no timestamp, no randomness, and no prose that is not derived from a field or the evidence catalog.

That makes the document a **deterministic projection**, which is the honest form of the reproducibility clause below: the same state *and the same durable narration* always render the same Markdown, because narration is durable organism state stored outside `State` (in `$MARROW_DATA/narrative.jsonl`). A render is a pure read — it writes nothing, including nothing to the store it reads.

**Invariant:** Docs are generated, never hand-edited. The rendered document is reproducible from the organism's state — same state, same narration, same Markdown — and no part of the docs is data that exists only in the document.
