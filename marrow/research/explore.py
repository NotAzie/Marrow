"""Checkpointed arXiv reading. Contract: contracts/research/explore.md"""

import re
import time

from marrow.body import budget
from marrow.hands import checkpoint
from marrow.memory import episodic, semantic
from marrow.research import beliefs, extract
from marrow.senses import papers

TOPICS = (
    '"intrinsic motivation"',
    '"continual learning"',
    '"open-ended learning"',
    '"active inference"',
)
MAX_CLAIMS = 5
RESEARCH_COST = 5
CLAIM_CONFIDENCE = 0.5
HISTORY_LIMIT = 10_000
MAX_SEARCH_PAGES = 20
_PROPOSITION = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|can|could|may|might|will|would|"
    r"do|does|did|show|shows|showed|demonstrate|demonstrates|demonstrated|"
    r"propose|proposes|proposed|present|presents|presented|introduce|introduces|"
    r"introduced|achieve|achieves|achieved|improve|improves|improved|use|uses|used|"
    r"find|finds|found|indicate|indicates|indicated|suggest|suggests|suggested|"
    r"reduce|reduces|reduced|increase|increases|increased|provide|provides|provided|"
    r"outperform|outperforms|outperformed|evaluate|evaluates|evaluated|reveal|reveals|"
    r"revealed|enable|enables|enabled|support|supports|supported|predict|predicts|"
    r"predicted|learn|learns|learned|compare|compares|compared|remain|remains|"
    r"remained|become|becomes|became|require|requires|required|allow|allows|allowed)\b",
    re.IGNORECASE,
)
_CHALLENGE_STOPWORDS = frozenset(
    "a an and are as at be been being by for from in into is it of on or that the "
    "their this to was were with".split()
)


def next_question():
    # Contract signature: next_question() -> question
    """Return the least-attempted topic, with the fixed topic order as a tie break."""
    counts = {topic: 0 for topic in TOPICS}
    for entry in episodic.tail(HISTORY_LIMIT):
        if entry.get("kind") == "research":
            topic = entry.get("body", {}).get("question")
            if topic in counts:
                counts[topic] += 1
    return min(TOPICS, key=lambda topic: counts[topic])


def read(question, tick, checkpoint_id, known_sources=()):
    # Contract signature: read(question, tick, checkpoint_id, known_sources=()) -> report
    """Search, fetch and evaluate one paper inside a caller-owned checkpoint."""
    _validate(question, tick, known_sources)
    checkpoint.restore(checkpoint_id)
    budget.spend(RESEARCH_COST)

    source = None
    search_start = _last_search_start(question)
    status = "failed"
    error = None
    seen = 0
    accepted = []
    rejected = []

    try:
        ids, source, search_start = _next_source(
            question, known_sources, search_start
        )
        if not ids:
            status = "no_results"
        elif source is None:
            status = "no_new_source"
        else:
            pdf = _request(papers.fetch, source)
            document = extract.text(pdf)
            abstract = _abstract_text(document)
            candidates = extract.claims(abstract)
            seen = len(candidates)
            selected = []
            for claim in candidates:
                if _is_proposition(claim["statement"]):
                    selected.append(claim)
                    if len(selected) == MAX_CLAIMS:
                        break
            for claim in selected:
                conflicts = beliefs.contradict(claim)
                if conflicts:
                    rejected.append({
                        "statement": claim["statement"],
                        "sources": [fact["source"] for fact in conflicts],
                    })
                elif semantic.contains(claim["statement"]):
                    continue
                else:
                    belief_id = beliefs.assert_(claim, source, CLAIM_CONFIDENCE)
                    accepted.append({
                        "id": belief_id,
                        "statement": claim["statement"],
                        "source": source,
                        "confidence": CLAIM_CONFIDENCE,
                    })
            status = "read"
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"

    episode_id = episodic.append(
        {
            "t": tick,
            "kind": "research",
            "body": {
                "question": question,
                "search_start": search_start,
                "status": status,
                "source": source,
                "claims_seen": seen,
                "claims": accepted,
                "conflicts": rejected,
                "error": error,
            },
        }
    )
    return {
        "status": status,
        "question": question,
        "source": source,
        "claims_seen": seen,
        "claims": accepted,
        "conflict_records": rejected,
        "beliefs_added": len(accepted),
        "conflicts": len(rejected),
        "error": error,
        "episode_id": episode_id,
    }


# Contract signature: challenge(fact_id, tick, checkpoint_id, known_sources=()) -> report
def challenge(fact_id, tick, checkpoint_id, known_sources=()):
    """Search for sourced claims that specifically conflict with a held fact."""
    if not isinstance(fact_id, str) or not fact_id.strip():
        raise ValueError("fact_id must be a non-empty string")
    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
        raise ValueError("tick must be an int >= 0")
    _validate("counterevidence", tick, known_sources)
    target = semantic.get(fact_id)
    if target is None:
        raise ValueError(f"unknown target fact id {fact_id!r}")
    question = _challenge_query(target["statement"])
    report = dict(read(question, tick, checkpoint_id, known_sources))
    counterevidence = []
    if report.get("status") == "read" and isinstance(report.get("source"), str):
        for conflict in report.get("conflict_records", []):
            statement = conflict.get("statement") if isinstance(conflict, dict) else None
            if not isinstance(statement, str) or not statement.strip():
                continue
            matches = beliefs.contradict({"statement": statement})
            matched_target = next((fact for fact in matches if fact.get("id") == fact_id), None)
            if matched_target is None:
                continue
            counterevidence.append({
                "statement": statement,
                "source": report["source"],
                "target_fact_id": fact_id,
                "target_source": target["source"],
            })
    search_status = report.get("status")
    if counterevidence:
        status = "counterevidence_found"
    elif search_status == "read":
        status = "searched_no_counterevidence"
    elif search_status == "failed":
        status = "unreachable"
    else:
        status = search_status
    report.update({
        "status": status,
        "search_status": search_status,
        "target": target,
        "counterevidence": counterevidence,
        "question": question,
    })
    report["challenge_episode_id"] = episodic.append({
        "t": tick,
        "kind": "belief_challenge",
        "body": {
            "target_fact_id": fact_id,
            "target_source": target["source"],
            "question": question,
            "status": status,
            "source": report.get("source"),
            "counterevidence": counterevidence,
            "error": report.get("error"),
        },
    })
    return report


def _challenge_query(statement):
    """Build a bounded quoted phrase from the target claim's content words."""
    words = [word.lower() for word in re.findall(r"[A-Za-z0-9]+", statement)
             if word.lower() not in _CHALLENGE_STOPWORDS]
    selected = words[:6]
    if not selected:
        raise ValueError("target fact has no searchable content words")
    return '"' + " ".join(selected) + '"'


def _request(function, *args):
    """Retry only the local arXiv rate refusal, never a failed HTTP request."""
    for attempt in range(3):
        try:
            return function(*args)
        except RuntimeError as exc:
            if "arXiv rate limit" not in str(exc) or attempt == 2:
                raise
            time.sleep(papers.RATE_LIMIT_SECONDS)
    raise RuntimeError("arXiv request did not complete after rate-limit waits")


def _next_source(question, known_sources, start):
    """Find the next unseen id by paging past already attempted results."""
    for _ in range(MAX_SEARCH_PAGES):
        ids = _request(papers.search_page, question, start)
        source = next((item for item in ids if item not in known_sources), None)
        if source is not None:
            return ids, source, start
        if len(ids) < papers.MAX_RESULTS:
            return ids, None, start
        start += papers.MAX_RESULTS
    return ids, None, start


def _last_search_start(question):
    """Resume at the most recently reached page for this exact question."""
    for entry in reversed(episodic.tail(HISTORY_LIMIT)):
        if entry.get("kind") != "research":
            continue
        body = entry.get("body", {})
        start = body.get("search_start")
        if body.get("question") == question and isinstance(start, int) and start >= 0:
            return start
    return 0


def _is_proposition(statement):
    """Reject common PDF layout fragments before they can become beliefs."""
    stripped = statement.strip()
    return bool(
        stripped
        and stripped[0].isupper()
        and stripped.endswith(".")
        and _PROPOSITION.search(stripped)
    )


def _abstract_text(document):
    """Return a line-normalized abstract region, or empty when unidentifiable."""
    introduction = re.search(
        r"\b(?:[0-9]+|[ivxlcdm]+)\.?\s+Introduction\b", document, re.IGNORECASE
    )
    if introduction is None:
        return ""
    opening = document[:introduction.start()]

    marker = re.search(r"\bAbstract\b\s*(?:[:.\u2014-])?", opening, re.IGNORECASE)
    if marker is not None:
        abstract = opening[marker.end():]
    else:
        lines = opening.splitlines(keepends=True)
        offset = 0
        start = None
        for line in lines:
            if len(line.strip()) >= 80:
                start = offset
                break
            offset += len(line)
        if start is None:
            return ""
        end = opening.find("\n\n", start)
        abstract = opening[start:] if end < 0 else opening[start:end]

    abstract = re.sub(r"-\s*\n\s*", "", abstract)
    abstract = re.sub(r"(?<!\n)\n(?!\n)", " ", abstract)
    return abstract.strip()


def _validate(question, tick, known_sources):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
        raise ValueError("tick must be an int >= 0")
    if not isinstance(known_sources, (list, tuple)) or any(
        not isinstance(source, str) or not source.strip() for source in known_sources
    ):
        raise ValueError("known_sources must be a list of non-empty source ids")
