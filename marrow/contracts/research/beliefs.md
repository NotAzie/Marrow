# research/beliefs.md

**Purpose:** Hold researched beliefs, each tied to a source.

**Signature:** `assert(claim, source, confidence)`; `contradict(claim) -> [fact]`

`revision(confidence, outcomes, prior_weight=2.0) -> report` summarizes a
Beta-Bernoulli posterior for exchangeable independent binary outcomes.
`revision_for_fact(fact_id, prior_weight=2.0) -> report` derives a report from
the fact's stored source-labelled resolution ledger without rewriting confidence.
`resolve(fact_id, outcome, source, state) -> resolution` records one explicit
binary outcome with a source id different from the fact's source id, after
checkpointing the data root.
`calibration() -> report` computes a fixed-bin reliability report over the
append-only resolution records.

**Inputs:** `claim` — claim dict from `research/extract.py`; `source` — non-empty source id (arXiv id or URL); `confidence` — float in [0.0, 1.0]; `claim` (in `contradict`) — the claim to test against held beliefs; `fact_id` — an existing semantic fact id; `outcome` — bool where true means an external evaluator recorded support and false means it recorded lack of support; `state` — the organism state to checkpoint before resolution writes.

**Outputs:** `assert_` returns the stored belief id; `contradict` returns facts that conflict with the claim, each with its source id and confidence. `resolve` returns the fact id, predicted confidence, binary outcome, both source ids, and checkpoint id. `calibration` returns count, mean Brier score, expected calibration error, and five fixed confidence bins with counts, mean prediction, and observed positive rate. Empty evidence reports count 0 and null score fields.
`revision` returns original confidence, prior weight, positive/negative outcome counts,
posterior mean and Beta parameters, plus an explicit exchangeability limitation.
It rejects non-finite numeric inputs and prior weights too small to represent
both Beta parameters; invalid floating-point values must not produce
success-shaped `NaN` or infinite reports.

**Model:** a belief *is* a source-cited fact, so `assert_` stores through `memory/semantic.py`'s `write` and inherits its rule — no fact without a non-empty source id — and returns that fact's id (`fact-1`, `fact-2`, ...). Only `statement` and `confidence` are stored; the semantic store owns its record shape, so a claim's `span` is not carried into the belief.

`contradict` is a lexical check, not logic: it pulls held beliefs mentioning the claim's content words (`SEARCH_K` = 50 at most) and reports the ones that share at least 60% of the smaller statement's content words while disagreeing on polarity — one statement contains a negation (`not`, `never`, `no`, `none`, `cannot`, contractions), the other does not. So `Drives never decay.` contradicts `Drives decay.`, a restatement does not, and a different subject does not. It only queries; nothing is pruned, rewritten, or deleted.

`resolve` accepts one external binary outcome per stored fact, requires the evaluator source-id string (after surrounding whitespace is stripped) to differ from that fact's source-id string, and never rewrites the fact or its original confidence. This checks only string inequality: it does not canonicalize source aliases, establish a distinct evidence-generation process, or authenticate the evaluator. The caller supplies both ids without identity verification. Before appending it saves a checkpoint. `$MARROW_DATA/belief_resolutions.json` stores the evaluation records through staged replacement, file fsync, atomic rename, and parent-directory fsync. `calibration` computes the Brier score from original confidence values and a 5-bin expected calibration error. Bins are `[0.0,0.2)`, `[0.2,0.4)`, `[0.4,0.6)`, `[0.6,0.8)`, and `[0.8,1.0]`. It measures agreement with supplied outcomes, not truth, evaluator reliability, or future calibration. Repeated evaluations of one fact are rejected so duplicate review cannot inflate the sample count.

**Failure modes:** missing, empty, or None `source` (ValueError — rejected, nothing stored); `confidence` outside [0.0, 1.0], non-numeric, or a bool (ValueError); non-finite revision inputs or a prior too small to represent both Beta parameters (ValueError); malformed claim, meaning not a dict or without a non-empty `statement` (ValueError, in both functions); unknown fact, non-boolean outcome, same/empty resolution source, or duplicate resolution (ValueError); corrupt/unreadable calibration store (OSError/ValueError propagates); a write failure after checkpoint triggers atomic-writer staging cleanup and rolls back. If rollback fails, a RuntimeError reports both failures; a staging-cleanup failure is chained under the original write error.

**Invariant:** A belief without a source id is invalid. The module has no path to store a belief lacking a resolvable source id, and `contradict` only reads — it never deletes or rewrites a belief. Resolution records are externally supplied, source-labelled outcomes; the module only enforces that the source-id strings differ after trimming surrounding whitespace. It does not enforce source identity, evidence independence, or authenticity. Resolutions do not alter the belief confidence being measured. Every calibration write is checkpointed first.
