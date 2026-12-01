# cognition/evaluator_catalog.md

**Purpose:** Resolve fixed, code-versioned task goals maintained separately
from inbox messages.

**Signature:** `resolve(case_id) -> case`; `case_ids() -> tuple[str, ...]`;
`fingerprint() -> hex sha256`; `evaluate(records) -> report`;
`evaluate_case(case_id, path, observed_bytes) -> verdict`

**Inputs:** `case_id` — a non-empty identifier from the curated file-content
catalog.

**Outputs:** A detached record containing the catalog version, case id, and
typed file-content goal. The catalog does not contain action steps; the
requesting task may propose one supported action, which is checked against the
catalog goal by the task parser and detached verifier. `case_ids` exposes the
ordered locked release identifiers. `fingerprint` provides a SHA-256 identity
for task provenance and catalog-release auditing. `evaluate(records)` returns
aggregate and per-split counts and rates for true/false accept and reject,
abstention, and train/held-out membership. It requires rollback evidence for
false accepts, false rejects, and true rejects. It does not execute tasks or
infer objective alignment.

**Failure modes:** Empty or non-string case id, or an unknown case id, raises
`ValueError`. Catalog records are static Python data; no filesystem or network
fallback is used.

**Invariant:** `evaluate` summarizes caller-supplied labels; it does not
independently verify expected outcomes, observed verdicts, or rollback. The
returned split metrics are descriptive and only as trustworthy as those
inputs. Inbox content cannot add, replace, or authorize catalog goals.
The catalog is code-versioned and outside the task sandbox, so the task sender
cannot edit its criteria through supported actions. It is an in-process,
curated goal authority, not a separately isolated evaluator service; it only
covers its enumerated file-content cases and does not establish human intent,
goal value, or general objective alignment.
