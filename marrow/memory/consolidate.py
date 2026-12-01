"""Sleep pass. Contract: contracts/memory/consolidate.md"""

import json
import os
import re
from collections import defaultdict
from pathlib import Path

# Episodes read per pass, and the confidence floor below which facts are pruned.
BATCH = 50
PRUNE_FLOOR = 0.2
_WORD = re.compile(r"[a-z0-9]+")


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
    concepts_written = _extract_concepts(episodes)
    return {
        "checkpoint_id": checkpoint_id,
        "episodes_read": len(episodes),
        "facts_written": len(written),
        "fact_ids": written,
        "facts_skipped": skipped,
        "pruned": pruned,
        "concepts_written": concepts_written,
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


def _extract_concepts(episodes):
    """Form bounded term co-occurrence concepts from repeated grounded claims."""
    claim_terms = defaultdict(set)
    claim_count = 0
    for episode in episodes:
        source = episode.get("id")
        if not isinstance(source, str) or not source:
            continue
        for claim in _claims(episode):
            statement = claim.get("statement")
            if not isinstance(statement, str) or not statement.strip():
                continue
            terms = set(_WORD.findall(statement.lower()))
            if len(terms) < 2:
                continue
            claim_count += 1
            for term in terms:
                claim_terms[term].update(terms - {term})

    concepts = []
    for term in sorted(claim_terms):
        peers = sorted(claim_terms[term])
        if len(peers) < 2:
            continue
        concepts.append({
            "name": term,
            "peers": peers[:32],
            "support": len(peers),
            "kind": "observational_term_concept",
        })

    if not concepts:
        return 0

    root = Path(os.environ.get("MARROW_DATA", str(Path(__file__).resolve().parents[1] / "data")))
    root.mkdir(parents=True, exist_ok=True)
    path = root / "concepts.json"
    existing = []
    if path.exists():
        try:
            existing_value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"concept store is unreadable: {exc}") from exc
        if not isinstance(existing_value, list):
            raise ValueError("concept store has an invalid shape")
        existing = existing_value

    by_name = {row["name"]: row for row in existing if isinstance(row, dict) and isinstance(row.get("name"), str)}
    added = 0
    for concept in concepts:
        previous = by_name.get(concept["name"])
        if previous == concept:
            continue
        if previous is None:
            added += 1
        by_name[concept["name"]] = concept
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            [by_name[name] for name in sorted(by_name)],
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return added
