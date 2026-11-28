"""Post-hoc review. Contract: contracts/cognition/critic.md"""


def review(trace, outcome):
    """Notes on a finished attempt; returns findings, never persists them."""
    steps = _trace(trace)
    passed, basis, verdict_reason = _outcome(outcome)
    observed = _observed(outcome, steps)
    notes = []

    for index, step in enumerate(steps):
        predicates = step.get("predicates") or {}
        if step.get("model") == "unknown" or predicates.get("within_sandbox") is False:
            notes.append(
                {
                    "kind": "wasted_step",
                    "evidence": {"step": index, "op": step.get("op")},
                    "recommendation": "drop this step, or make it modellable, before the next attempt",
                }
            )

    for index, seen in enumerate(observed):
        predicted = steps[index].get("predicted_effect")
        if predicted is not None and predicted != seen:
            notes.append(
                {
                    "kind": "misjudged_effect",
                    "evidence": {"step": index, "predicted": predicted, "observed": seen},
                    "recommendation": "predict this effect differently, or stop trusting the trace here",
                }
            )

    if not passed:
        notes.append(
            {
                "kind": "would_fail_again",
                "evidence": {"basis": basis, "reason": verdict_reason, "steps": len(steps)},
                "recommendation": "re-plan rather than replay: the same steps would fail again",
            }
        )
    return notes


def _trace(trace):
    if not isinstance(trace, (list, tuple)):
        raise ValueError("trace must be the ordered list returned by cognition/plan.py")
    for step in trace:
        if not isinstance(step, dict):
            raise ValueError("every trace entry must be a dict")
    return list(trace)


def _outcome(outcome):
    """(passed, basis, verdict reason) from the outcome's explicit pass/fail."""
    if not isinstance(outcome, dict):
        raise ValueError("outcome must be a dict")

    verdict = outcome.get("verdict")
    if verdict is not None:
        passed = getattr(verdict, "pass_", None)
        if not isinstance(passed, bool):
            raise ValueError("outcome verdict must be a cognition/verify.py Verdict")
        return passed, "verdict", getattr(verdict, "reason", None)

    ok = outcome.get("ok")
    if isinstance(ok, bool):
        return ok, "ok", None

    raise ValueError("outcome carries neither ok nor a Verdict; review does not guess pass/fail")


def _observed(outcome, steps):
    """Observed effects aligned with the trace, when the outcome carries them."""
    observed = outcome.get("observed")
    if observed is None:
        return []
    if not isinstance(observed, (list, tuple)) or len(observed) != len(steps):
        raise ValueError("outcome.observed must align with the trace, one effect per step")
    return list(observed)
