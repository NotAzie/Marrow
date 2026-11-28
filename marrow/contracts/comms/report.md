# comms/report.md

**Purpose:** Summarize the organism for the human.

**Signature:** `digest(state) -> text`

**Inputs:** `state` — a `core/state.py` `State`.

**Outputs:** `text` — a short plain-language digest in five lines: the tick, what it is doing (top goal with rationale and progress, plus how many more are queued), current drives sorted by name, the most recent change the state itself records (the top goal's `last_progress` and how many ticks ago that was), and anything needing the human's attention.

**Failure modes:** missing required state fields (ValueError); `state` not JSON-native (ValueError); a queued goal missing one of the fields the digest prints (ValueError). `digest` returns text and opens no path, so OSError is only whatever the caller does with the text.

**Model:** attention is raised for a drive below `LOW_DRIVE` (0.3), an empty queue (it will idle), a queued goal already at progress 1.0, and an empty self-model; otherwise the line reads `nothing needs you right now.`

The "what changed since last report" of the purpose is reported as **what the state records as recent**, not as a diff: a true diff needs the previous digest, and this module is forbidden to store one — writing it would break the read-only invariant below. Serialising digests to compare them is the caller's job, and the text is deterministic so that comparison works.

**Invariant:** For the human, read-only. Generating a digest reads state and writes nothing but the returned text — no memory writes, no checkpoint, no state mutation, no message sent through `senses/user.py`.
