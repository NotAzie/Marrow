"""Structural conformance checks.

These pass against the bones and must keep passing as bodies land: they encode
the signatures in MANIFEST.md, the contract-per-module rule, and the two
standing rules about imports and randomness. They are the tests that catch
drift, so keep them strict.
"""

import ast
import importlib
import inspect
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"

MODULES = (
    "core/state.py",
    "core/drives.py",
    "core/rng.py",
    "core/tick.py",
    "core/clock.py",
    "memory/episodic.py",
    "memory/semantic.py",
    "memory/consolidate.py",
    "memory/index.py",
    "cognition/goals.py",
    "cognition/plan.py",
    "cognition/verify.py",
    "cognition/critic.py",
    "cognition/world_model.py",
    "cognition/tasks.py",
    "senses/fs.py",
    "senses/web.py",
    "senses/papers.py",
    "senses/user.py",
    "hands/exec.py",
    "hands/sandbox.py",
    "hands/checkpoint.py",
    "hands/rollback.py",
    "body/watchdog.py",
    "body/budget.py",
    "body/health.py",
    "body/lifecycle.py",
    "self/model.py",
    "self/narrative.py",
    "self/journal.py",
    "self/docs.py",
    "self/capabilities.py",
    "research/extract.py",
    "research/beliefs.py",
    "research/explore.py",
    "comms/report.py",
    "config.py",
    "main.py",
)

# Module-level callables and class constructors: parameter names, in order.
SIGNATURES = {
    "core/state.py": {"State": ("drives", "memory_ref", "self_model", "goal_queue", "tick", "seed")},
    "core/drives.py": {
        "decay": ("vec", "dt"),
        "satisfy": ("vec", "drive", "amount"),
        "affect": ("vec",),
        "demote_stalled": ("goals", "n"),
    },
    "core/rng.py": {"Rng": ("seed",)},
    "core/tick.py": {"run_tick": ("state",)},
    "core/clock.py": {"now": (), "elapsed": ("since",)},
    "memory/episodic.py": {"append": ("entry",), "tail": ("n",), "range": ("t0", "t1")},
    "memory/semantic.py": {"write": ("fact", "source"), "get": ("fact_id",), "query": ("terms", "k"), "contains": ("statement",), "prune": ("threshold",), "fingerprint": ()},
    "memory/consolidate.py": {"sleep_pass": ("episodic", "semantic")},
    "memory/index.py": {"build": ("entries",), "lookup": ("terms",)},
    "cognition/goals.py": {"generate": ("state",), "score": ("g", "state"), "queue": ("candidates", "k")},
    "cognition/plan.py": {"expand": ("goal", "state"), "dry_run": ("steps", "state")},
    "cognition/verify.py": {
        "Verdict": ("pass_", "reason"), "check": ("artifact", "criteria"),
        "validate": ("criteria",),
    },
    "cognition/tasks.py": {"parse": ("message",), "dequeue": ("messages",)},
    "cognition/critic.py": {"review": ("trace", "outcome")},
    "cognition/world_model.py": {
        "capture": ("step",),
        "observe": ("before", "action", "after", "outcome"),
        "predict": ("before", "action"),
        "simulate": ("before", "action", "sample"),
        "rollout": ("before", "actions", "max_branches"),
        "calibrate": (),
        "hypothesize": ("action", "min_support"),
        "evaluate_hypothesis": ("hypothesis",),
    },
    "senses/fs.py": {"list": ("p",), "read": ("p",), "stat": ("p",)},
    "senses/web.py": {"fetch": ("url",)},
    "senses/papers.py": {"search": ("q",), "search_page": ("q", "start"), "fetch": ("id",)},
    "senses/user.py": {"pending": (), "reply": ("text",)},
    "hands/exec.py": {"run": ("step", "state")},
    "hands/sandbox.py": {"confine": ("path",), "allow": ("op",)},
    "hands/checkpoint.py": {"save": ("state",), "restore": ("id",), "list": ()},
    "hands/rollback.py": {"undo": ("checkpoint_id",)},
    "body/watchdog.py": {"arm": (), "trip": ("reason",)},
    "body/budget.py": {"spend": ("n",), "remaining": (), "replenish": ()},
    "body/lifecycle.py": {"advance": ("state",), "rest": ("state",)},
    "body/health.py": {"sample": (), "degraded": ()},
    "self/model.py": {"update": ("observation",), "describe": (), "procedures": ()},
    "self/narrative.py": {"append": ("event",), "read_recent": ()},
    "self/journal.py": {"write": ("entry",)},
    "self/docs.py": {"render": ("state",)},
    "self/capabilities.py": {
        "scorecard": (), "render": (), "main": ("argv",),
    },
    "research/extract.py": {"text": ("pdf_bytes",), "claims": ("text",)},
    "research/beliefs.py": {
        "assert_": ("claim", "source", "confidence"),
        "contradict": ("claim",),
        "resolve": ("fact_id", "outcome", "source", "state"),
        "calibration": (),
    },
    "research/explore.py": {"next_question": (), "read": ("question", "tick", "checkpoint_id", "known_sources"), "challenge": ("fact_id", "tick", "checkpoint_id", "known_sources")},
    "comms/report.py": {"digest": ("state",)},
    "config.py": {"settings": ("env",)},
    "main.py": {"main": ("argv",)},
}

# Instance methods, `self` included because they are read off the class.
METHODS = {
    ("core/rng.py", "Rng"): {
        "choice": ("self", "seq"),
        "pick": ("self", "seq"),
        "float": ("self", "lo", "hi"),
        "weighted": ("self", "items", "weights"),
    },
    ("cognition/verify.py", "Verdict"): {"__init__": ("self", "pass_", "reason")},
}

NON_STDLIB_ALLOWED = {("research/extract.py", "pypdf")}

RANDOMNESS_MARKERS = (
    "import random",
    "from random",
    "import secrets",
    "from secrets",
    "urandom",
    "numpy.random",
    "uuid4",
)

CONTRACT_SECTIONS = ("**Purpose:**", "**Signature:**", "**Inputs:**", "**Outputs:**",
                     "**Failure modes:**", "**Invariant:**")


def module_name(rel):
    return "marrow." + rel.removesuffix(".py").replace("/", ".")


def imports_of(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return found


class TestSignatures(unittest.TestCase):
    def test_signature_table_covers_every_module(self):
        self.assertEqual(set(SIGNATURES), set(MODULES))

    def test_public_params_match_contract(self):
        for rel, expected in SIGNATURES.items():
            mod = importlib.import_module(module_name(rel))
            for name, params in expected.items():
                with self.subTest(module=rel, name=name):
                    obj = getattr(mod, name)
                    got = tuple(inspect.signature(obj).parameters)
                    self.assertEqual(got, params)

    def test_method_params_match_contract(self):
        for (rel, cls_name), methods in METHODS.items():
            cls = getattr(importlib.import_module(module_name(rel)), cls_name)
            for name, params in methods.items():
                with self.subTest(module=rel, cls=cls_name, method=name):
                    got = tuple(inspect.signature(getattr(cls, name)).parameters)
                    self.assertEqual(got, params)

    def test_no_extra_public_callables(self):
        for rel, expected in SIGNATURES.items():
            mod = importlib.import_module(module_name(rel))
            got = {
                name
                for name in dir(mod)
                if not name.startswith("_")
                and getattr(getattr(mod, name), "__module__", None) == mod.__name__
                and callable(getattr(mod, name))
            }
            with self.subTest(module=rel):
                self.assertEqual(got, set(expected))


class TestContracts(unittest.TestCase):
    def test_every_module_has_a_contract(self):
        for rel in MODULES:
            with self.subTest(module=rel):
                self.assertTrue((CONTRACTS / rel).with_suffix(".md").is_file())

    def test_every_contract_has_all_sections(self):
        for rel in MODULES:
            text = (CONTRACTS / rel).with_suffix(".md").read_text()
            for section in CONTRACT_SECTIONS:
                with self.subTest(module=rel, section=section):
                    self.assertIn(section, text)

    def test_no_orphan_contracts(self):
        expected = {(rel.removesuffix(".py") + ".md") for rel in MODULES}
        found = {p.relative_to(CONTRACTS).as_posix() for p in CONTRACTS.rglob("*.md")}
        self.assertEqual(found, expected)


class TestStandingRules(unittest.TestCase):
    def test_imports_are_stdlib_except_pypdf_in_extract(self):
        stdlib = set(sys.stdlib_module_names)
        for rel in MODULES:
            for name in imports_of(ROOT / rel):
                if name == "marrow":
                    continue
                with self.subTest(module=rel, imported=name):
                    if (rel, name) in NON_STDLIB_ALLOWED:
                        continue
                    self.assertIn(name, stdlib)

    def test_pypdf_is_never_imported_at_module_import_time(self):
        # extract.py may name pypdf, but only inside the function body, so the
        # tree imports cleanly on a bare stdlib install.
        for rel in MODULES:
            if rel == "research/extract.py":
                continue
            with self.subTest(module=rel):
                self.assertNotIn("pypdf", (ROOT / rel).read_text())

    def test_only_rng_touches_randomness(self):
        for rel in MODULES:
            if rel == "core/rng.py":
                continue
            source = (ROOT / rel).read_text()
            for marker in RANDOMNESS_MARKERS:
                with self.subTest(module=rel, marker=marker):
                    self.assertNotIn(marker, source)

    def test_no_module_imports_the_test_suite(self):
        for rel in MODULES:
            with self.subTest(module=rel):
                self.assertNotIn("tests", imports_of(ROOT / rel))
