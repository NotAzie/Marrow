"""Fixtures shared by the marrow test suite.

Fixtures only build inputs, temp homes, and reference values named by the
contracts. They never stand in for a module under test: if a module is still a
stub, the test that exercises it is skipped with `pending`.

Read the contract before the fixture: tests/support.py encodes `contracts/`,
not the other way round.
"""

import json
import os
import re
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path


def is_behavior_subject(op, subject):
    """Return whether an event names a typed work target for behavior metrics."""
    if not isinstance(subject, str) or not subject:
        return False
    if op in {"search_papers", "ask_user"}:
        return True
    if op == "fetch_url":
        return subject.startswith(("http://", "https://"))
    if op == "rest":
        return subject == "episodic-memory"
    if op in {"run_shell", "assert_belief", "contradict_belief"}:
        return False
    return "/" in subject or bool(re.fullmatch(r"\d{4}\.\d{4,5}v\d+", subject))

# --- reference values fixed by the contracts -------------------------------

STATE_FIELDS = ("drives", "memory_ref", "self_model", "goal_queue", "tick", "seed")

DRIVES = {"curiosity": 0.6, "safety": 0.9, "energy": 0.4}

TRIP_REASONS = ("budget", "tick_timeout", "repeated_action", "drift")

BUDGET_UNITS = 100

SOURCE_ARXIV = "2401.01234"
SOURCE_URL = "https://arxiv.org/abs/2401.01234"
SOURCE_USER = "user:msg-1"

CRITERIA = (
    {"kind": "exists", "name": "artifact exists"},
    {"kind": "json_native", "name": "artifact is JSON-native"},
)

PDF_FIXTURE = Path(__file__).resolve().with_name("fixtures") / "minimal.pdf"


def pending(module):
    """Skip tests for a module that is still a stub, naming its contract."""
    contract = f"contracts/{module.removesuffix('.py')}.md"
    return unittest.skip(
        f"{module} is a stub; read {contract}, then remove this skip"
    )


# --- core/state.py ---------------------------------------------------------

def make_drives():
    return dict(DRIVES)


def make_goal(goal_id="g1", progress=0.5, reversibility=0.8, cost=2.0, last_progress=0):
    """One goal record: the fields cognition/goals.py scores and drives.py demotes."""
    return {
        "id": goal_id,
        "progress": progress,
        "reversibility": reversibility,
        "cost": cost,
        "rationale": f"fixture goal {goal_id}",
        "last_progress": last_progress,
    }


def make_goals():
    return [
        make_goal("g1", progress=0.9, reversibility=0.9, cost=1.0),
        make_goal("g2", progress=0.2, reversibility=0.5, cost=4.0),
        make_goal("g3", progress=0.5, reversibility=1.0, cost=1.0),
    ]


def make_state(tick=0, seed=7, goal_queue=None):
    from marrow.core.state import State

    return State(
        drives=make_drives(),
        memory_ref="mem:fixture",
        self_model={"note": "fixture"},
        goal_queue=list(goal_queue) if goal_queue else [],
        tick=tick,
        seed=seed,
    )


def state_fields(state):
    return {name: getattr(state, name) for name in STATE_FIELDS}


def state_snapshot(state):
    """Stable JSON text of a state, for before/after equality checks."""
    return json.dumps(state_fields(state), sort_keys=True)


def roundtrip(state):
    from marrow.core.state import State

    return State(**json.loads(state_snapshot(state)))


# --- memory/ ---------------------------------------------------------------

def make_episode(t=0, kind="act", body=None):
    return {"t": t, "kind": kind, "body": body if body is not None else {"note": "fixture"}}


def make_episodes(n=5, start=0):
    return [
        make_episode(t=start + i, kind="act" if i % 2 == 0 else "observe")
        for i in range(n)
    ]


def make_fact(statement="Drives decay exponentially.", confidence=0.8):
    return {"statement": statement, "confidence": confidence}


# --- cognition/ ------------------------------------------------------------

def make_criteria():
    return [dict(c) for c in CRITERIA]


def make_artifact():
    return {"kind": "note", "body": "fixture artifact"}


# --- senses/ and research/ -------------------------------------------------

def minimal_pdf_bytes():
    """602-byte valid one-page PDF containing 'Marrow conformance fixture.'"""
    return PDF_FIXTURE.read_bytes()


def make_claim(statement="Drives decay exponentially.", span=(0, 27)):
    return {"statement": statement, "span": list(span), "source": SOURCE_ARXIV}


# --- hands/ and body/ ------------------------------------------------------

@contextmanager
def temp_dir(prefix="marrow-test-"):
    """A throwaway directory that is also the sandbox root while it is open."""
    previous = os.environ.get("MARROW_SANDBOX")
    with tempfile.TemporaryDirectory(prefix=prefix) as path:
        os.environ["MARROW_SANDBOX"] = path
        try:
            yield Path(path)
        finally:
            if previous is None:
                os.environ.pop("MARROW_SANDBOX", None)
            else:
                os.environ["MARROW_SANDBOX"] = previous


@contextmanager
def isolated_store():
    """Point MARROW_DATA at a throwaway root, then restore it.

    Memory stores are durable, so every test that writes one runs inside this
    or it would see records from the previous run.
    """
    previous = os.environ.get("MARROW_DATA")
    previous_budget = os.environ.get("MARROW_BUDGET")
    with tempfile.TemporaryDirectory(prefix="marrow-data-") as path:
        os.environ["MARROW_DATA"] = path
        os.environ["MARROW_BUDGET"] = "100"
        try:
            yield Path(path)
        finally:
            from marrow.runtime.actions import action_journal_path
            action_root = action_journal_path(path).parent
            if action_root.exists():
                shutil.rmtree(action_root)
            if previous is None:
                os.environ.pop("MARROW_DATA", None)
            else:
                os.environ["MARROW_DATA"] = previous
            if previous_budget is None:
                os.environ.pop("MARROW_BUDGET", None)
            else:
                os.environ["MARROW_BUDGET"] = previous_budget
