"""Bounded, evidence-linked models of observed message sources."""

import json
import os
from pathlib import Path


def _store():
    return Path(os.environ.get("MARROW_DATA", str(Path(__file__).resolve().parents[1] / "data")))


def _load():
    path = _store() / "social.json"
    if not path.exists():
        return {"agents": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"social model is unreadable: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("agents"), dict):
        raise ValueError("social model has an invalid shape")
    return value


def _save(value):
    path = _store()
    path.mkdir(parents=True, exist_ok=True)
    target = path / "social.json"
    temporary = path / "social.json.tmp"
    temporary.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, target)


def _copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


# Contract signature: observe(sender, claim, evidence_id=None) -> report
def observe(sender, claim, evidence_id=None):
    """Record a source-linked claim without inferring belief or intent as fact."""
    if not isinstance(sender, str) or not sender.strip():
        raise ValueError("sender must be a non-empty string")
    if not isinstance(claim, dict):
        raise ValueError("claim must be an object")
    claim = _copy(claim)
    if evidence_id is not None and (
        not isinstance(evidence_id, str) or not evidence_id.strip()
    ):
        raise ValueError("evidence_id must be a non-empty string or None")

    model = _load()
    agents = model["agents"]
    agent = agents.setdefault(sender, {
        "sender": sender,
        "observations": [],
        "attributed_goals": [],
        "trust": {"status": "unknown", "support": 0},
    })
    agent["observations"].append({
        "claim": claim,
        **({"evidence_id": evidence_id} if evidence_id is not None else {}),
    })
    del agent["observations"][:-200]
    _save(model)
    return describe(sender)


# Contract signature: attribute_goal(sender, goal, evidence_id=None) -> report
def attribute_goal(sender, goal, evidence_id=None):
    """Add a labelled goal attribution; it is not evidence of the sender's internal state."""
    if not isinstance(sender, str) or not sender.strip():
        raise ValueError("sender must be a non-empty string")
    if not isinstance(goal, dict):
        raise ValueError("goal must be an object")
    if evidence_id is not None and (
        not isinstance(evidence_id, str) or not evidence_id.strip()
    ):
        raise ValueError("evidence_id must be a non-empty string or None")
    model = _load()
    agent = model["agents"].setdefault(sender, {
        "sender": sender,
        "observations": [],
        "attributed_goals": [],
        "trust": {"status": "unknown", "support": 0},
    })
    agent["attributed_goals"].append({
        "goal": _copy(goal),
        "kind": "attributed",
        **({"evidence_id": evidence_id} if evidence_id is not None else {}),
    })
    del agent["attributed_goals"][:-100]
    _save(model)
    return describe(sender)


# Contract signature: assess_trust(sender, outcomes) -> report
def assess_trust(sender, outcomes):
    """Summarize observed outcomes; does not authorize identity or intent."""
    if not isinstance(sender, str) or not sender.strip():
        raise ValueError("sender must be a non-empty string")
    if not isinstance(outcomes, list):
        raise ValueError("outcomes must be a list")
    normalized = []
    evidence_ids = set()
    for outcome in outcomes:
        if not isinstance(outcome, dict) or not isinstance(outcome.get("matched"), bool):
            raise ValueError("trust outcome requires a boolean matched field")
        evidence_id = outcome.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ValueError("trust outcome requires a non-empty evidence_id")
        evidence_id = evidence_id.strip()
        if evidence_id in evidence_ids:
            raise ValueError("trust outcome evidence_id values must be unique")
        evidence_ids.add(evidence_id)
        normalized.append({"evidence_id": evidence_id, "matched": outcome["matched"]})
    if not normalized:
        raise ValueError("outcomes must not be empty")
    model = _load()
    agent = model["agents"].setdefault(sender, {
        "sender": sender,
        "observations": [],
        "attributed_goals": [],
        "trust": {"status": "unknown", "support": 0},
    })
    support = len(normalized)
    matched = sum(row["matched"] for row in normalized)
    agent["trust"] = {
        "status": "measured",
        "support": support,
        "matched": matched,
        "match_rate": round(matched / support, 6),
        "evidence_ids": [row["evidence_id"] for row in normalized],
    }
    _save(model)
    return describe(sender)


# Contract signature: describe(sender) -> report
def describe(sender):
    """Return a detached description with explicit attribution limits."""
    if not isinstance(sender, str) or not sender.strip():
        raise ValueError("sender must be a non-empty string")
    model = _load()
    agent = model["agents"].get(sender)
    if agent is None:
        return {
            "sender": sender,
            "status": "unknown",
            "observations": 0,
            "attributed_goals": 0,
            "trust": {"status": "unknown", "support": 0},
            "limit": "No attributed internal state is inferred; only recorded messages and outcomes are modeled.",
        }
    return _copy({
        "sender": sender,
        "status": "observed",
        "observations": len(agent.get("observations", [])),
        "attributed_goals": len(agent.get("attributed_goals", [])),
        "trust": agent.get("trust", {"status": "unknown", "support": 0}),
        "limit": "Messages and goal labels are attributed from evidence; no attributed internal state is established. Sender identity, beliefs, intent, and trustworthiness remain uncertain.",
    })
