# research/beliefs.md

**Purpose:** Hold researched beliefs, each tied to a source.

**Signature:** `assert(claim, source, confidence)`; `contradict(claim) -> [fact]`

**Inputs:** `claim` — claim dict from `research/extract.py`; `source` — non-empty source id (arXiv id or URL); `confidence` — float in [0.0, 1.0]; `claim` (in `contradict`) — the claim to test against held beliefs.

**Outputs:** `assert_` returns the stored belief id; `contradict` returns facts that conflict with the claim, each with its source id and confidence.

**Model:** a belief *is* a source-cited fact, so `assert_` stores through `memory/semantic.py`'s `write` and inherits its rule — no fact without a non-empty source id — and returns that fact's id (`fact-1`, `fact-2`, ...). Only `statement` and `confidence` are stored; the semantic store owns its record shape, so a claim's `span` is not carried into the belief.

`contradict` is a lexical check, not logic: it pulls held beliefs mentioning the claim's content words (`SEARCH_K` = 50 at most) and reports the ones that share at least 60% of the smaller statement's content words while disagreeing on polarity — one statement contains a negation (`not`, `never`, `no`, `none`, `cannot`, contractions), the other does not. So `Drives never decay.` contradicts `Drives decay.`, a restatement does not, and a different subject does not. It only queries; nothing is pruned, rewritten, or deleted.

**Failure modes:** missing, empty, or None `source` (ValueError — rejected, nothing stored); `confidence` outside [0.0, 1.0], non-numeric, or a bool (ValueError); malformed claim, meaning not a dict or without a non-empty `statement` (ValueError, in both functions).

**Invariant:** A belief without a source id is invalid. The module has no path to store a belief lacking a resolvable source id, and `contradict` only reads — it never deletes or rewrites a belief.
