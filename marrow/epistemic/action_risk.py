"""Shared risk-cost semantics for planners and environment action profiles."""

_ACTION_RISK_COSTS = {
    "observation": 0.0,
    "bounded": 0.05,
    "irreversible": 1.0,
    "terminal": 0.0,
    "unknown": 0.1,
}


def action_risk_cost(observation, action_verb, safety_status, empirical_risk, risk_penalty):
    """Return a cost, not a probability; unknown safety is never silently treated as safe."""
    metadata = getattr(observation, "metadata", None)
    if metadata is None and isinstance(observation, dict):
        metadata = observation.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError("observation metadata must be a dict")

    profiles = metadata.get("action_risk_profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError("action_risk_profiles must be a dict")
    profile = profiles.get(action_verb, "unknown")
    if not isinstance(profile, str) or profile not in _ACTION_RISK_COSTS:
        raise ValueError(f"invalid action risk profile for {action_verb!r}: {profile!r}")

    if safety_status == "unsafe":
        return risk_penalty
    empirical_cost = risk_penalty * empirical_risk
    if safety_status == "safe":
        return empirical_cost
    if safety_status != "unknown":
        raise ValueError(f"invalid safety status: {safety_status!r}")
    return max(empirical_cost, risk_penalty * _ACTION_RISK_COSTS[profile])
