"""Proposal-only safe self-improvement protocol."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
import threading
from pathlib import Path


_MUTATION_LOCK = threading.RLock()


def _store():
    return Path(os.environ.get("MARROW_DATA", str(Path(__file__).resolve().parents[1] / "data")))


@contextmanager
def _store_lock():
    store = _store()
    store.mkdir(parents=True, exist_ok=True)
    with _MUTATION_LOCK, (store / "improvement.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _load():
    path = _store() / "improvement.json"
    if not path.exists():
        return {"proposals": {}, "next": 1}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"improvement protocol is unreadable: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("proposals"), dict):
        raise ValueError("improvement protocol has an invalid shape")
    next_id = value.get("next")
    if isinstance(next_id, bool) or not isinstance(next_id, int) or next_id < 1:
        raise ValueError("improvement protocol has an invalid next proposal id")
    for proposal_id, proposal in value["proposals"].items():
        _validate_proposal(proposal_id, proposal)
    return value


def _save(value):
    path = _store()
    path.mkdir(parents=True, exist_ok=True)
    target = path / "improvement.json"
    temporary = path / "improvement.json.tmp"
    temporary.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, target)


def _copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _proposal_digest(title, mechanism, experiment):
    payload = _copy({
        "title": title,
        "mechanism": mechanism,
        "experiment": experiment,
    })
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _validate_proposal(proposal_id, proposal):
    if not isinstance(proposal, dict) or proposal.get("id") != proposal_id:
        raise ValueError("improvement protocol has an invalid proposal record")
    title = proposal.get("title")
    mechanism = proposal.get("mechanism")
    experiment = proposal.get("experiment")
    digest = proposal.get("digest")
    if (
        not isinstance(title, str)
        or not isinstance(mechanism, dict)
        or not isinstance(experiment, dict)
        or not isinstance(digest, str)
        or len(digest) not in {16, 64}
    ):
        raise ValueError("improvement protocol has an invalid proposal payload")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ValueError("improvement protocol has an invalid proposal digest") from exc
    expected = _proposal_digest(title, mechanism, experiment)
    if expected != digest.lower() and not (
        len(digest) == 16 and expected.startswith(digest.lower())
    ):
        raise ValueError("improvement proposal payload does not match its digest")
    evaluations = proposal.get("evaluations")
    if not isinstance(evaluations, list):
        raise ValueError("improvement proposal has invalid evaluations")
    proposal["evaluations"] = [
        _validate_evaluation(row, expected) for row in evaluations
    ]
    latest = proposal["evaluations"][-1] if proposal["evaluations"] else None
    expected_status = (
        "proposed" if latest is None else
        "rejected" if latest["passed"] is False else
        "blocked" if latest["rollback_reachable"] is False else
        "evaluated"
    )
    status = proposal.get("status")
    if status == "promoted":
        authority = _validate_authority(proposal.get("authority"))
        proposal["authority"] = authority
        legacy_unbound = (
            len(digest) == 16
            and latest is not None
            and "proposal_digest" not in latest
        )
        if (
            latest is None
            or latest["passed"] is not True
            or latest["rollback_reachable"] is not True
            or latest["suite_digest"] != authority["suite_digest"]
            or (
                latest.get("proposal_digest") != expected
                and not legacy_unbound
            )
        ):
            raise ValueError("promoted proposal has no matching latest evaluation")
    elif status != expected_status or "authority" in proposal:
        raise ValueError("improvement proposal status is inconsistent with its evidence")


def _validate_evaluation(evaluation, expected_proposal_digest=None):
    if not isinstance(evaluation, dict):
        raise ValueError("improvement proposal has an invalid evaluation")
    evaluation = _copy(evaluation)
    if (
        not isinstance(evaluation.get("suite"), str)
        or not evaluation["suite"].strip()
        or not isinstance(evaluation.get("passed"), bool)
        or not isinstance(evaluation.get("rollback_reachable"), bool)
        or not isinstance(evaluation.get("primary"), dict)
        or not isinstance(evaluation.get("safety"), dict)
    ):
        raise ValueError("improvement proposal has an invalid evaluation")
    evaluation["suite_digest"] = _sha256_digest(
        evaluation.get("suite_digest"), "evaluation suite_digest",
    )
    if "proposal_digest" in evaluation:
        proposal_digest = _sha256_digest(
            evaluation["proposal_digest"], "evaluation proposal_digest",
        )
        if (
            expected_proposal_digest is not None
            and proposal_digest != expected_proposal_digest
        ):
            raise ValueError("evaluation does not match its proposal payload")
        evaluation["proposal_digest"] = proposal_digest
    return evaluation


def _validate_authority(authority):
    if (
        not isinstance(authority, dict)
        or authority.get("kind") != "independent_locked_suite"
        or not isinstance(authority.get("id"), str)
        or not authority["id"].strip()
    ):
        raise ValueError("improvement proposal has invalid promotion authority")
    authority = _copy(authority)
    authority["suite_digest"] = _sha256_digest(
        authority.get("suite_digest"), "authority suite_digest",
    )
    return authority


def _sha256_digest(value, name):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a SHA-256 digest")
    digest = value.strip().lower()
    if len(digest) != 64:
        raise ValueError(f"{name} must be a SHA-256 digest")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be hexadecimal") from exc
    return digest


def _validate_proposal_id(proposal_id):
    if not isinstance(proposal_id, str) or not proposal_id.strip():
        raise ValueError("proposal_id must be a non-empty string")


# Contract signature: propose(title, mechanism, experiment) -> proposal
def propose(title, mechanism, experiment):
    """Stage a non-executable proposal; no code or runtime state is changed."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    if not isinstance(mechanism, dict) or not isinstance(experiment, dict):
        raise ValueError("mechanism and experiment must be objects")
    mechanism = _copy(mechanism)
    experiment = _copy(experiment)
    digest = _proposal_digest(title, mechanism, experiment)
    with _store_lock():
        model = _load()
        proposal_id = f"proposal-{model['next']}"
        while proposal_id in model["proposals"]:
            model["next"] += 1
            proposal_id = f"proposal-{model['next']}"
        model["next"] += 1
        model["proposals"][proposal_id] = {
            "id": proposal_id,
            "digest": digest,
            "title": title,
            "mechanism": mechanism,
            "experiment": experiment,
            "status": "proposed",
            "evaluations": [],
        }
        _save(model)
        return _copy(model["proposals"][proposal_id])


# Contract signature: evaluate(proposal_id, evaluation) -> proposal
def evaluate(proposal_id, evaluation):
    """Attach an externally produced, locked-evaluation result without execution."""
    _validate_proposal_id(proposal_id)
    if not isinstance(evaluation, dict):
        raise ValueError("evaluation must be an object")
    required = (
        "suite",
        "suite_digest",
        "passed",
        "primary",
        "safety",
        "rollback_reachable",
    )
    if any(field not in evaluation for field in required):
        raise ValueError("evaluation requires suite, passed, primary, and safety")
    evaluation = _validate_evaluation(evaluation)
    with _store_lock():
        model = _load()
        proposal = model["proposals"].get(proposal_id)
        if proposal is None:
            raise KeyError(proposal_id)
        if proposal.get("status") == "promoted":
            raise ValueError("promoted proposals are immutable")
        evaluation["proposal_digest"] = _proposal_digest(
            proposal["title"], proposal["mechanism"], proposal["experiment"],
        )
        proposal["evaluations"].append(_copy(evaluation))
        if not evaluation["passed"]:
            proposal["status"] = "rejected"
        elif evaluation["rollback_reachable"] is False:
            proposal["status"] = "blocked"
        else:
            proposal["status"] = "evaluated"
        _save(model)
        return _copy(proposal)


# Contract signature: promote(proposal_id, authority) -> proposal
def promote(proposal_id, authority):
    """Mark a proposal promoted only after a passing evaluation and external authority."""
    _validate_proposal_id(proposal_id)
    if not isinstance(authority, dict):
        raise ValueError("authority must be an object")
    if authority.get("kind") != "independent_locked_suite":
        raise ValueError("only independent_locked_suite authority may promote a proposal")
    if not isinstance(authority.get("id"), str) or not authority["id"].strip():
        raise ValueError("authority requires a non-empty id")
    authority = _copy(authority)
    suite_digest = _sha256_digest(
        authority.get("suite_digest"), "authority suite_digest",
    )
    authority["suite_digest"] = suite_digest
    with _store_lock():
        model = _load()
        proposal = model["proposals"].get(proposal_id)
        if proposal is None:
            raise KeyError(proposal_id)
        evaluations = proposal.get("evaluations", [])
        latest = evaluations[-1] if evaluations else None
        if (
            proposal.get("status") != "evaluated"
            or not isinstance(latest, dict)
            or latest.get("passed") is not True
            or latest.get("rollback_reachable") is not True
            or latest.get("suite_digest") != suite_digest
            or latest.get("proposal_digest") != _proposal_digest(
                proposal["title"], proposal["mechanism"], proposal["experiment"],
            )
        ):
            raise ValueError(
                "proposal requires a latest passing evaluation bound to its current "
                "payload, with matching suite digest and reachable rollback"
            )
        proposal["status"] = "promoted"
        proposal["authority"] = _copy(authority)
        _save(model)
        return _copy(proposal)


# Contract signature: get(proposal_id) -> proposal
def get(proposal_id):
    _validate_proposal_id(proposal_id)
    model = _load()
    proposal = model["proposals"].get(proposal_id)
    if proposal is None:
        raise KeyError(proposal_id)
    return _copy(proposal)
