"""Phase 8 Unified ReasoningCortex combining symbolic deduction/abduction/analogy/temporal/deontic/math with neural confidence. Contract: contracts/reasoning/cortex.md"""

from marrow.reasoning.abduction_analogy import AbductiveReasoner, AnalogicalMapper, CreativeSynthesizer
from marrow.reasoning.formal_hybrid import (
    DeonticLegalReasoner,
    MathematicalScientificReasoner,
    TemporalSpatialReasoner,
)


class ReasoningCortex:
    """Unified Phase 8 hybrid neuro-symbolic reasoning hub across all formal and empirical reasoning paradigms."""

    def __init__(self, max_abduction_depth=8, beam_width=24):
        self.abducer = AbductiveReasoner(max_depth=int(max_abduction_depth))
        self.analogy = AnalogicalMapper(beam_width=int(beam_width))
        self.creative = CreativeSynthesizer()
        self.temporal_spatial = TemporalSpatialReasoner()
        self.legal = DeonticLegalReasoner()
        self.math_science = MathematicalScientificReasoner()
        self._query_count = 0

    def hybrid_rank_hypotheses(self, neural_probs, formal_statuses):
        """Neuro-symbolic fusion: zero out formally falsified/forbidden candidates and renormalize neural priors."""
        self._query_count += 1
        weighted = {}
        for hid, prob in neural_probs.items():
            status = formal_statuses.get(hid, "consistent")
            if status in ("inconsistent", "forbidden", "falsified", False):
                weighted[hid] = 0.0
            else:
                weighted[hid] = max(0.0, float(prob))
        tot = sum(weighted.values())
        if tot <= 1e-12:
            return {"distribution": {k: 0.0 for k in weighted}, "all_falsified": True}
        return {
            "distribution": {k: round(v / tot, 6) for k, v in weighted.items()},
            "all_falsified": False,
        }

    def export_state(self):
        return {
            "max_abduction_depth": self.abducer.max_depth,
            "beam_width": self.analogy.beam_width,
            "query_count": self._query_count,
        }

    def load_state(self, state):
        if not isinstance(state, dict):
            raise ValueError("ReasoningCortex state must be dict")
        self.abducer = AbductiveReasoner(max_depth=int(state.get("max_abduction_depth", 8)))
        self.analogy = AnalogicalMapper(beam_width=int(state.get("beam_width", 24)))
        self._query_count = int(state.get("query_count", 0))
