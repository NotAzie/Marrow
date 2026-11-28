"""Sleep pass. Contract: contracts/memory/consolidate.md"""

# Episodes read per pass, and the confidence floor below which facts are pruned.
BATCH = 50
PRUNE_FLOOR = 0.2


def sleep_pass(episodic, semantic):
    """Promote claims carried by recent episodes into facts, under a checkpoint.

    Refuses before reading or writing anything unless `hands/checkpoint.py`
    reports an available checkpoint id, which the report then names.
    """
    checkpoint_id = _require_checkpoint()

    episodes = episodic.tail(BATCH)
    written = []
    skipped = []
    seen = set()

    for episode in episodes:
        source = episode.get("id")
        for claim in _claims(episode):
            statement = claim.get("statement")
            if not isinstance(source, str) or not source:
                skipped.append({"statement": statement, "reason": "episode carries no source id"})
                continue
            if not isinstance(statement, str) or not statement.strip():
                skipped.append({"statement": statement, "reason": "claim carries no statement"})
                continue
            key = (statement, source)
            if key in seen or _already_stored(semantic, statement):
                continue
            seen.add(key)
            fact = {"statement": statement}
            if "confidence" in claim:
                fact["confidence"] = claim["confidence"]
            try:
                written.append(semantic.write(fact, source))
            except ValueError as exc:
                skipped.append({"statement": statement, "reason": str(exc)})

    pruned, _ = semantic.prune(PRUNE_FLOOR)
    return {
        "checkpoint_id": checkpoint_id,
        "episodes_read": len(episodes),
        "facts_written": len(written),
        "fact_ids": written,
        "facts_skipped": skipped,
        "pruned": pruned,
    }


def _require_checkpoint():
    from marrow.hands import checkpoint

    ids = checkpoint.list()
    if not ids:
        raise RuntimeError("sleep pass refuses to run: no checkpoint available")
    return ids[-1]


def _claims(episode):
    """Claims an episode states outright: a `claims` list, or a single statement."""
    body = episode.get("body")
    if not isinstance(body, dict):
        return []
    claims = body.get("claims")
    if isinstance(claims, list):
        return [claim for claim in claims if isinstance(claim, dict)]
    if isinstance(body.get("statement"), str):
        return [body]
    return []


def _already_stored(semantic, statement):
    return semantic.contains(statement)
