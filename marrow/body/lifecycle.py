"""Checkpointed wake and rest transitions. Contract: contracts/body/lifecycle.md"""

from marrow.body import budget
from marrow.core import drives
from marrow.cognition import verify
from marrow.core.state import State
from marrow.core.tick import run_tick
from marrow.hands import checkpoint, rollback
from marrow.memory import consolidate, episodic, semantic
from marrow.research import beliefs, explore
from marrow.self import model, narrative

WORK_COST = 2
REST_ENERGY_THRESHOLD = 1.0
REST_DRIVE_RECOVERY = 0.8
RESEARCH_THRESHOLD = 0.7


def advance(state):
    # Contract signature: advance(state) -> report
    """Charge one checkpointed work cycle, or return a rest transition."""
    if (budget.remaining() < WORK_COST
            or state.drives.get("energy", 0.0) >= REST_ENERGY_THRESHOLD
            or state.drives.get("research", 0.0) >= RESEARCH_THRESHOLD):
        return rest(state)

    checkpoint_id = checkpoint.save(state)
    try:
        successor = run_tick(state)
    except BaseException as exc:
        _undo(checkpoint_id, exc)
        raise
    return {"kind": "tick", "state": successor, "checkpoint_id": checkpoint_id}


def rest(state):
    """Consolidate a replay batch and recover under one rollback checkpoint."""
    # Contract signature: rest(state) -> report
    checkpoint_id = checkpoint.save(state)
    try:
        balance = budget.replenish()
        research_report = None
        if (state.drives.get("research", 0.0) >= RESEARCH_THRESHOLD
                and budget.remaining() >= explore.RESEARCH_COST):
            history = episodic.tail(explore.HISTORY_LIMIT)
            ledger = state.self_model.get("research", {})
            persisted_sources = ledger.get("sources", []) if isinstance(ledger, dict) else []
            recent_sources = [
                entry.get("body", {}).get("source")
                for entry in history
                if entry.get("kind") == "research"
                and entry.get("body", {}).get("source")
            ]
            known_sources = list(dict.fromkeys(
                source
                for source in list(persisted_sources) + recent_sources
                if isinstance(source, str) and source.strip()
            ))
            target = _challenge_candidate(history)
            if target is not None:
                research_report = explore.challenge(
                    target["id"], state.tick, checkpoint_id, known_sources
                )
            else:
                question = explore.next_question()
                research_report = explore.read(
                    question, state.tick, checkpoint_id, known_sources
                )
            research_report = dict(research_report)
            stored_claims = []
            for claim in research_report.get("claims", []):
                fact_id = claim.get("id") if isinstance(claim, dict) else None
                stored_claims.append(semantic.get(fact_id) if isinstance(fact_id, str) else None)
            verified_conflicts = []
            for conflict in research_report.get("conflict_records", []):
                statement = conflict.get("statement") if isinstance(conflict, dict) else None
                sources = []
                if isinstance(statement, str) and statement.strip():
                    sources = sorted([
                        fact["source"] for fact in beliefs.contradict({"statement": statement})
                        if isinstance(fact.get("source"), str) and fact["source"].strip()
                    ])
                verified_conflicts.append({"statement": statement, "sources": sources})
            verdict = verify.check(
                research_report,
                [{
                    "kind": "sourced_research",
                    "name": "source-backed claim disposition",
                    "stored_claims": stored_claims,
                    "verified_conflicts": verified_conflicts,
                }],
            )
            research_report["task_verification"] = {
                "pass": verdict.pass_, "reason": verdict.reason,
            }

        sleep_report = consolidate.sleep_pass(episodic, semantic)

        levels = dict(state.drives)
        if "energy" in levels:
            levels = drives.satisfy(
                levels, "energy", min(REST_DRIVE_RECOVERY, levels["energy"])
            )
        if "research" in levels:
            levels["research"] = 0.0

        episode_id = episodic.append(
            {
                "t": state.tick,
                "kind": "rest",
                "body": {
                    "episodes_read": sleep_report["episodes_read"],
                    "facts_written": sleep_report["facts_written"],
                    "budget": balance,
                    "research": research_report,
                    "energy_recovered": state.drives.get("energy", 0.0) - levels.get("energy", 0.0),
                    "checkpoint_id": checkpoint_id,
                },
            }
        )
        self_model = model.update(
            {
                "kind": "rest",
                "tick": state.tick,
                "episode": episode_id,
                "facts_written": sleep_report["facts_written"],
                "research": research_report,
            }
        )
        narrative.append(
            {
                "t": state.tick,
                "kind": "rest",
                "text": (
                    f"I rested after reviewing {sleep_report['episodes_read']} episodes; "
                    f"I kept {sleep_report['facts_written']} sourced facts and recovered my budget."
                    + _research_narrative(research_report)
                ),
            }
        )
        rested = State(
            drives=levels,
            memory_ref=state.memory_ref,
            self_model=self_model,
            goal_queue=state.goal_queue,
            tick=state.tick,
            seed=state.seed,
        )
    except BaseException as exc:
        _undo(checkpoint_id, exc)
        raise

    return {
        "kind": "rest",
        "state": rested,
        "checkpoint_id": checkpoint_id,
        "sleep": sleep_report,
        "research": research_report,
    }


def _challenge_candidate(history):
    """Select the weakest unchallenged low-confidence sourced fact, if any."""
    challenged = {
        entry.get("body", {}).get("target_fact_id")
        for entry in history
        if entry.get("kind") == "belief_challenge"
        and isinstance(entry.get("body"), dict)
    }
    candidates = semantic.query(
        ["the", "is", "are", "was", "were", "has", "have", "can", "will", "of", "in", "a"],
        100,
    )
    eligible = [
        fact for fact in candidates
        if fact.get("id") not in challenged
        and isinstance(fact.get("confidence"), (int, float))
        and not isinstance(fact.get("confidence"), bool)
        and fact["confidence"] <= 0.4
    ]
    return min(eligible, key=lambda fact: (fact["confidence"], fact["id"])) if eligible else None


def _research_narrative(report):
    if report is None:
        return ""
    question = report["question"]
    if report.get("task_verification", {}).get("pass") is True:
        return (
            f" I read arXiv {report['source']} about {question} and kept "
            f"{report['beliefs_added']} sourced claims after checking them for conflicts."
        )
    if report["status"] == "read":
        return (
            f" I read arXiv {report['source']} about {question}, but its claim outcome "
            "did not pass the source-backed research check."
        )
    if report["status"] == "failed":
        return f" I tried to research {question}, but the read failed: {report['error']}."
    return f" I searched for {question}, but found {report['status'].replace('_', ' ')}."


def _undo(checkpoint_id, original):
    try:
        rollback.undo(checkpoint_id)
    except Exception as rollback_error:
        raise RuntimeError(
            f"lifecycle rollback failed for {checkpoint_id}: {rollback_error}"
        ) from original
