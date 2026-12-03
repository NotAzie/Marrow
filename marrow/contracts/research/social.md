**Purpose:** Maintain bounded, provenance-linked observations and goal attributions for other message sources.

**Signature:** `observe(sender, claim, evidence_id=None) -> report`; `attribute_goal(sender, goal, evidence_id=None) -> report`; `assess_trust(sender, outcomes) -> report`; `describe(sender) -> report`

**Inputs:** Sender ids and evidence labels are non-empty strings. Claims and goals are JSON-native objects. Each trust outcome has a boolean `matched` field and a distinct non-empty `evidence_id`.

**Outputs:** Detached reports identify observation and attribution counts plus a trust summary containing its matched count, rate, support, and evidence ids. No report authenticates a sender or establishes an internal mental state.

**Model:** The module records sender-authored claims and labels separately from verified facts in `$MARROW_DATA/social.json`; changes use staged replacement, file fsync, atomic rename, and parent-directory fsync. Goal attributions are explicitly marked `attributed`, never internal-state claims. Trust outcomes are caller-supplied observed-match labels retained with source ids; ids are not resolved or authenticated, and the match rate is not a verified trustworthiness estimate. Identity, intent, belief, and trustworthiness remain uncertain absent external evidence.

**Failure modes:** Empty ids, non-object claims/goals, malformed evidence labels, unreadable social state, missing/duplicate trust outcome source ids, and malformed trust outcomes raise `ValueError`; file or directory synchronization errors propagate as `OSError`.

**Invariant:** State is detached and JSON-native. Evidence ids are optional source labels, not authority proof. The module performs no network or identity-authentication I/O.
