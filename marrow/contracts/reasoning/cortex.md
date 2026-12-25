# reasoning/cortex.py

**Purpose:** Unify Phase 8 deduction, abduction, analogy, temporal/spatial, deontic/legal, mathematical/scientific, and hybrid neuro-symbolic hypothesis ranking inside `ReasoningCortex`.

**Signature:**
- `ReasoningCortex(max_abduction_depth=8, beam_width=24)`

**Inputs:** Neural/probabilistic candidate priors paired with formal consistency/normative statuses, plus checkpoint state dicts.

**Outputs:** Formally filtered and renormalized posterior distributions (`hybrid_rank_hypotheses`) and JSON-native `export_state()`/`load_state()`.

**Failure modes:** Non-dict state payloads raise `ValueError`; when all candidates are formally falsified, `all_falsified=True` is returned cleanly.

**Invariant:** Pure Python stdlib + `marrow.*`, deterministic state evolution, and full roundtrip persistence.
