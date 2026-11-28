"""Acceptance tests for organism.py.  Run:  python -m unittest test_organism -v"""
import json, os, shutil, tempfile, unittest
from unittest import mock

import organism as O

CORRECT = {"linear": "last_diff", "quadratic": "second_diff", "geometric": "ratio", "fibonacci": "fib"}


def rd(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def wr(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def jsonl(path):
    return [json.loads(ln) for ln in rd(path).split("\n") if ln.strip()]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="org_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def root(self, name="a"):
        return os.path.join(self.tmp, name)

    def meta(self, org, f):
        return os.path.join(org.sb.root, ".meta", f)

    def journal_files(self, org):
        return [f for f in os.listdir(os.path.join(org.sb.root, ".meta", "journal")) if f.startswith("j_")]


class TestDrives(Base):
    def test_decay_under_no_action(self):
        d = {"energy": 0.9, "novelty": 0.4, "competence": 0.5, "prediction_error": 0.3, "contact": 0.4}
        prev, prev_aff = dict(d), O.affect(d)["valence"]
        for _ in range(40):
            O.decay_drives(d)
            for n in ("energy", "novelty", "competence", "contact"):
                self.assertLessEqual(d[n], prev[n])        # satisfaction drains
            self.assertGreaterEqual(d["prediction_error"], prev["prediction_error"])  # uncertainty accumulates
            aff = O.affect(d)["valence"]
            self.assertLessEqual(aff, prev_aff + 1e-12)    # affect can only worsen with no action
            prev, prev_aff = dict(d), aff
        for _ in range(500):
            O.decay_drives(d)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in d.values()))   # bounded
        self.assertEqual((d["energy"], d["prediction_error"]), (0.0, 1.0))

    def test_affect_is_pure(self):
        d = {"energy": 0.2, "novelty": 0.1, "competence": 0.9, "prediction_error": 0.6, "contact": 0.3}
        before = json.dumps(d, sort_keys=True)
        self.assertEqual(O.affect(d), O.affect(dict(d)))
        self.assertEqual(json.dumps(d, sort_keys=True), before)   # input untouched


class TestGoals(Base):
    def test_demotion_on_stalled_progress(self):
        st, sb, rng = O.State(), O.Sandbox(self.root()), O.RNG(1)
        O.inject(sb, "msg_1.txt", "hello there friend")
        O.GoalGenerator.refresh(st, sb, rng)
        kinds = {g["kind"] for g in st.goals}
        self.assertTrue({"practice", "respond"} <= kinds)
        head = next(g for g in st.goals if g["id"] == st.queue[0])
        before = O.GoalGenerator.score(st, head)
        for i in range(O.DEMOTE_N):                    # baseline + (N-1) flat observations: not demoted yet
            self.assertEqual(O.GoalGenerator.observe(st, head, 0.5), "ok", i)
        self.assertEqual(head["flat"], O.DEMOTE_N - 1)
        self.assertEqual(O.GoalGenerator.observe(st, head, 0.5), "demoted")   # N flat observations -> demote
        self.assertEqual((head["demotions"], head["flat"]), (1, 0))
        self.assertAlmostEqual(O.GoalGenerator.score(st, head), before * O.DEMOTE_FACTOR, places=9)
        self.assertAlmostEqual(head["score"], before * O.DEMOTE_FACTOR, places=9)   # re-scored in place
        # keep stalling: after MAX_DEMOTIONS the goal is dropped and its key cooled down
        verdict = "ok"
        for _ in range(O.DEMOTE_N * O.MAX_DEMOTIONS):
            verdict = O.GoalGenerator.observe(st, head, 0.5) if verdict != "dropped" else verdict
        self.assertEqual(verdict, "dropped")
        self.assertNotIn(head["id"], [g["id"] for g in st.goals])
        self.assertTrue(O.GoalGenerator.suppressed(st, head["kind"], head["key"]))

    def test_moving_progress_never_demotes(self):
        st, sb, rng = O.State(), O.Sandbox(self.root()), O.RNG(1)
        O.GoalGenerator.refresh(st, sb, rng)
        g = st.goals[0]
        for i in range(30):
            self.assertEqual(O.GoalGenerator.observe(st, g, i * 0.01), "ok")
        self.assertEqual(g["demotions"], 0)


class TestExecutorAndVerifier(Base):
    def make(self, **kw):
        org = O.Organism(self.root(), seed=5, **kw)
        org.state.authored.append("workspace/practice_log.txt")
        return org

    def test_verifier_rejection_rolls_back_with_no_residue(self):
        org = self.make()
        wr(os.path.join(org.sb.root, "workspace", "practice_log.txt"), "pre-existing line\n")  # append target to restore
        digest = org.sb.tree_digest()
        real = O.Planner.plan

        def wrong(kind, public, ctx):                  # valid plan, deliberately wrong predictions
            p = real(kind, public, ctx)
            p["actions"][0]["content"] = json.dumps({"predictions": [0, 0, 0]})
            return p
        with mock.patch.object(O.Planner, "plan", staticmethod(wrong)):
            info = org.tick()
        self.assertFalse(info["ok"])
        self.assertEqual(org.sb.tree_digest(), digest)                       # files identical to before
        self.assertEqual(rd(os.path.join(org.sb.root, "workspace", "practice_log.txt")), "pre-existing line\n")
        self.assertEqual(self.journal_files(org), [])                        # journal cleaned
        self.assertEqual(os.listdir(os.path.join(org.sb.root, ".meta", "tmp")), [])
        self.assertEqual(org.state.authored, ["workspace/practice_log.txt"])  # nothing recorded as authored
        entries = org.ledger.entries()
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries[0]["cause"].startswith("verifier rejected"))
        self.assertEqual(entries[0]["spec_change"]["type"], "penalize_strategy")
        self.assertTrue(org.ledger.verify_chain())
        self.assertLess(list(org.state.rules["penalty"].values())[0], 1.0)   # spec change actually applied
        self.assertEqual(org.state.tick, 1)

    def test_verified_success_commits(self):
        org = self.make()
        with mock.patch.object(O.Planner, "choose_strategy", staticmethod(lambda fam, ctx: CORRECT[fam])):
            org.tick()
        self.assertTrue(any(f.startswith("pred_") for f in os.listdir(os.path.join(org.sb.root, "workspace"))))
        self.assertEqual(self.journal_files(org), [])
        self.assertGreater(org.state.skill, 0.0)
        self.assertEqual(org.ledger.entries(), [])

    def test_verifier_is_independent_and_pure(self):
        crit = {"kind": "practice", "family": "linear", "params": {"a": 1, "d": 2}, "n_given": 6,
                "n_predict": 3, "min_accuracy": 0.66}
        art = {"path": "workspace/x.json", "content": json.dumps({"predictions": [13, 15, 17]})}
        snap = json.dumps(crit, sort_keys=True)
        self.assertEqual(O.verify(art, crit)[0], True)
        self.assertEqual(O.verify({"path": "p", "content": "not json"}, crit)[0], False)
        self.assertEqual(O.verify(art, {"kind": "nope"})[0], False)
        self.assertEqual(json.dumps(crit, sort_keys=True), snap)             # inputs not mutated

    def test_sandbox_rejects_escapes(self):
        sb = O.Sandbox(self.root())
        outside = os.path.join(self.tmp, "outside.txt")
        wr(outside, "secret")
        os.symlink(outside, os.path.join(sb.root, "workspace", "link.txt"))
        for bad, write in (("../x", True), ("/etc/passwd", False), ("workspace/../../x", True), ("inbox/x", True),
                           ("workspace/sub/x", True), ("workspace/link.txt", False), (".meta/ledger.jsonl", True)):
            with self.assertRaises(O.SandboxViolation, msg=bad):
                sb.resolve(bad, write=write)
        self.assertEqual(sb.listing("workspace"), [])                        # symlinks are not even listed

    def test_mutation_refused_without_dry_run_trace(self):
        org = self.make()
        plan = {"kind": "practice", "artifact": "workspace/a.json",
                "actions": [{"op": "write", "path": "workspace/a.json", "content": "{}"}]}
        with self.assertRaises(O.SandboxViolation):
            org.exe.run(0, plan, [], {"kind": "practice"}, lambda: None)
        self.assertEqual(org.sb.listing("workspace"), [])


class TestCheckpoint(Base):
    def test_restore_mid_tick(self):
        a = O.Organism(self.root("a"), seed=9, world=O.DemoWorld())
        for _ in range(5):
            a.tick()
        before = a.snapshot()
        with mock.patch.object(O, "verify", side_effect=RuntimeError("crash after mutation")):
            with self.assertRaises(RuntimeError):
                a.tick()                                # mutations were applied, then the tick died
        self.assertEqual(a.snapshot(), before)          # state, RNG and files exactly as before the tick
        self.assertEqual(self.journal_files(a), [])
        a.tick()                                        # resume the tick for real
        b = O.Organism(self.root("b"), seed=9, world=O.DemoWorld())
        for _ in range(6):
            b.tick()                                    # control: never crashed
        self.assertEqual(a.snapshot(), b.snapshot())

    def test_boot_rolls_back_orphaned_journal(self):
        a = O.Organism(self.root(), seed=3)
        for _ in range(3):
            a.tick()
        digest = a.sb.tree_digest()
        a.exe.apply(a.state.tick, 0, {"op": "write", "path": "workspace/orphan.txt", "content": "x"})  # simulated kill -9
        self.assertTrue(os.path.exists(os.path.join(a.sb.root, "workspace", "orphan.txt")))
        b = O.Organism(self.root(), seed=3)             # new process on the same directory
        self.assertEqual(b.sb.tree_digest(), digest)
        self.assertEqual(self.journal_files(b), [])
        self.assertEqual(b.state.tick, 3)

    def test_corrupt_checkpoint_is_skipped(self):
        a = O.Organism(self.root(), seed=3)
        a.tick()
        newest = sorted(f for f in os.listdir(a.ckpt.dir) if f.endswith(".json"))[-1]
        wr(os.path.join(a.ckpt.dir, newest), '{"sha": "bad", "body": "{}"}')
        _, _, label, path = a.ckpt.load_latest()
        self.assertNotIn(newest, path)

    def test_sleep_pass_triggers_on_energy_and_is_checkpointed(self):
        org = O.Organism(self.root(), seed=4)
        for _ in range(4):
            org.tick()
        org.state.drives["energy"] = 0.1
        labels_before = len(os.listdir(org.ckpt.dir))
        org.tick()
        self.assertEqual(org.state.semantic["sleeps"], 1)
        self.assertGreater(org.state.drives["energy"], 0.1)
        self.assertTrue(all(e.get("folded") for e in org.state.episodic))
        self.assertGreater(org.state.semantic["kind_stats"]["practice"]["n"], 0)
        labels = [org.ckpt.load(os.path.join(org.ckpt.dir, f))[2] for f in sorted(os.listdir(org.ckpt.dir)) if f.endswith(".json")]
        self.assertIn("sleep_pre", labels)
        self.assertIn("sleep_post", labels)


class TestWatchdog(Base):
    def stuck_plan(self):
        def fake(kind, public, ctx):
            return {"kind": kind, "goal_id": ctx["goal_id"], "artifact": "workspace/stuck.json", "meta": {},
                    "actions": [{"op": "write", "path": "workspace/stuck.json", "content": "{}"}]}
        return mock.patch.object(O.Planner, "plan", staticmethod(fake))

    def test_trip_on_repeated_action(self):
        org = O.Organism(self.root(), seed=2)
        with self.stuck_plan():
            result = org.run(50)
        self.assertEqual(result, "repeated_action")
        self.assertEqual(org.state.tick, O.REPEAT_R)    # halted right after the R-th identical action
        halt = json.loads(rd(org.halt_path))
        self.assertEqual(halt["code"], "repeated_action")
        events = jsonl(self.meta(org, "log.jsonl"))
        self.assertTrue(any(e["ev"] == "watchdog_trip" for e in events))   # fired to the log
        last = org.ledger.entries()[-1]
        self.assertEqual(last["spec_change"]["type"], "ban_signature")
        self.assertIn(last["spec_change"]["sig"], org.state.rules["bans"])  # spec change applied
        self.assertEqual(org.sb.listing("workspace"), [])                   # failed plans left no residue
        self.assertTrue(org.ledger.verify_chain())
        self.assertEqual(org.run(5), "halted_marker")                       # stays halted until operator clears it
        self.assertEqual(org.state.tick, O.REPEAT_R)

    def test_banned_signature_is_never_executed(self):
        org = O.Organism(self.root(), seed=2)
        with self.stuck_plan():
            org.run(50)
            os.remove(org.halt_path)
            org.tick()
        self.assertEqual(org.sb.listing("workspace"), [])
        self.assertTrue(any(e["ev"] == "banned_plan" for e in jsonl(self.meta(org, "log.jsonl"))))

    def test_budget_cap_halts_cleanly(self):
        org = O.Organism(self.root(), seed=2, budget_cap=3.0)
        self.assertEqual(org.run(20), "budget")
        self.assertLessEqual(org.state.spent, 3.0)      # the over-budget tick was refused, not executed
        self.assertTrue(os.path.exists(org.halt_path))

    def test_timeout_restores_state(self):
        ticks = iter(range(0, 10_000, 10))
        org = O.Organism(self.root(), seed=2, clock=lambda: next(ticks), tick_timeout=5.0)
        before = org.snapshot()
        self.assertEqual(org.run(3), "timeout")
        self.assertEqual(org.snapshot()["tree"], before["tree"])
        self.assertEqual(org.state.tick, 0)

    def test_hard_kill_file(self):
        org = O.Organism(self.root(), seed=2)
        org.tick()
        wr(self.meta(org, "KILL"), "")
        self.assertEqual(org.run(5), "hard_kill")
        self.assertEqual(org.state.tick, 1)
        self.assertEqual(org.ledger.entries(), [])      # operator kill is logged, not a defect

    def test_drift_monitor_trips_on_invariant_violation(self):
        org = O.Organism(self.root(), seed=2)
        org.tick()
        org.state.drives["novelty"] = float("nan")
        with self.assertRaises(O.WatchdogTrip) as cm:
            org.dog.after_tick(org.state, {"sig": None})
        self.assertEqual(cm.exception.code, "drift")


class TestLedger(Base):
    def test_ledger_requires_cause_and_spec_change(self):
        led = O.Ledger(os.path.join(self.tmp, "l.jsonl"))
        with self.assertRaises(ValueError):
            led.append(1, "g1", "practice", "  ", {"type": "ban_signature", "sig": "x"})
        with self.assertRaises(ValueError):
            led.append(1, "g1", "practice", "cause", {"type": "do_nothing"})
        led.append(1, "g1", "practice", "cause", {"type": "ban_signature", "sig": "x"})
        led.append(2, "g1", "practice", "cause2", {"type": "ban_signature", "sig": "y"})
        self.assertTrue(led.verify_chain())
        lines = rd(led.path).split("\n")
        lines[0] = lines[0].replace("cause", "tampered")
        wr(led.path, "\n".join(lines))
        self.assertFalse(led.verify_chain())             # tampering is detectable


class TestDeterminism(Base):
    def run_org(self, name, seed, n=60):
        org = O.Organism(self.root(name), seed=seed, world=O.DemoWorld())
        self.assertEqual(org.run(n), "completed")
        return org

    def test_same_seed_same_everything(self):
        a, b = self.run_org("a", 11), self.run_org("b", 11)
        self.assertEqual(a.snapshot(), b.snapshot())
        self.assertEqual(jsonl(self.meta(a, "log.jsonl")), jsonl(self.meta(b, "log.jsonl")))
        self.assertEqual(jsonl(self.meta(a, "ledger.jsonl")), jsonl(self.meta(b, "ledger.jsonl")))
        c = self.run_org("c", 12)
        self.assertNotEqual(a.snapshot()["state"], c.snapshot()["state"])    # the seed actually matters

    def test_same_seed_plus_same_state_reproduces_the_tick(self):
        a = self.run_org("a", 21, n=25)
        shutil.copytree(a.sb.root, self.root("b"))       # clone the full persisted state
        b = O.Organism(self.root("b"), seed=999, world=O.DemoWorld())   # seed ignored: RNG restored from checkpoint
        self.assertEqual(a.snapshot()["state"], b.snapshot()["state"])
        self.assertEqual(a.rng.dump(), b.rng.dump())
        ia, ib = a.tick(), b.tick()
        self.assertEqual(ia, ib)
        self.assertEqual(a.snapshot()["state"], b.snapshot()["state"])
        self.assertEqual(a.snapshot()["tree"], b.snapshot()["tree"])

    def test_long_run_stays_inside_the_sandbox_and_invariants_hold(self):
        a = self.run_org("a", 31, n=120)
        self.assertEqual(O.check_invariants(a.state), [])
        self.assertTrue(a.ledger.verify_chain())
        self.assertEqual(self.journal_files(a), [])
        self.assertEqual(sorted(os.listdir(self.root("a"))), [".meta", "inbox", "outbox", "workspace"])


if __name__ == "__main__":
    unittest.main()
