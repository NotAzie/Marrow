"""Phase 8 Reasoning package: abduction, structure-mapping analogy, temporal/spatial, deontic/legal, math/scientific, and neuro-symbolic hybrid ReasoningCortex."""

from marrow.reasoning.abduction_analogy import AbductiveReasoner, AnalogicalMapper
from marrow.reasoning.cortex import ReasoningCortex
from marrow.reasoning.formal_hybrid import (
    DeonticLegalReasoner,
    MathematicalScientificReasoner,
    TemporalSpatialReasoner,
)

__all__ = [
    "AbductiveReasoner",
    "AnalogicalMapper",
    "TemporalSpatialReasoner",
    "DeonticLegalReasoner",
    "MathematicalScientificReasoner",
    "ReasoningCortex",
]
