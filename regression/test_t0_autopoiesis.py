"""Tier 0 Blind Behavioral Proof (N=20, state reset): autopoiesis repairs broken internal components (corrupted/missing state.json, stale/wiped FTS5 indexes, quarantined plugin) without prompt."""

import tempfile
import unittest
from pathlib import Path

from marrow.core.rng import Rng
from marrow.core.state import State
from marrow.runtime.kernel import RuntimeKernel
from marrow.runtime.plugins import PluginManifest

_ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _rand_tok(rng, prefix, n=6):
    return prefix + "".join(rng.choice(_ALPH) for _ in range(n))


class TestTier0Autopoiesis(unittest.TestCase):
    def test_autonomous_component_repair_without_prompt_20_runs(self):
        passes = 0
        for run_idx in range(20):
            rng = Rng(65_000 + run_idx * 151)
            cue = _rand_tok(rng, "AUTO", 6)
            secret = _rand_tok(rng, "HEAL", 7)
            expected_tick = 3 + (run_idx % 5)

            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    for _ in range(expected_tick):
                        st = k1.step_transaction(
                            st,
                            lambda cur, _ctx: State(
                                cur.drives, cur.memory_ref,
                                {**cur.self_model, "healthy": True},
                                cur.goal_queue, cur.tick + 1, cur.seed,
                            ),
                            name="warm",
                        )
                    # Note: NO manual checkpoint.save() — step_transaction() must persist post-commit checkpoints itself!
                    fact_id = k1.remember_fact(st, f"Sector {cue} repair key is {secret}", source="core")
                    k1.store.upsert_belief(
                        {"id": f"belief-{run_idx}", "proposition": f"Belief {cue} tracks {secret}", "source_id": "core"}
                    )

                # Rotate state.json failure modes: truncated JSON, wrong-schema JSON, empty file, or deleted file
                mode = run_idx % 4
                state_file = d_root / "state.json"
                if mode == 0:
                    state_file.write_text('{"corrupt": [1, 2,', encoding="utf-8")
                elif mode == 1:
                    state_file.write_text("[]", encoding="utf-8")
                elif mode == 2:
                    state_file.write_text("", encoding="utf-8")
                else:
                    state_file.unlink()

                # Open cold kernel: MUST repair state.json automatically during load_or_init_state() without prompt!
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    # 2. Inject FTS5 desync: alternate full wipe vs same-count stale content corruption
                    with k2.store._conn:
                        if run_idx % 2 == 0:
                            k2.store._conn.execute("DELETE FROM memory_facts_fts")
                            k2.store._conn.execute("DELETE FROM beliefs_fts")
                        else:
                            k2.store._conn.execute("DELETE FROM memory_facts_fts WHERE id = ?", (fact_id,))
                            k2.store._conn.execute(
                                "INSERT INTO memory_facts_fts(id, statement, source) VALUES (?, ?, ?)",
                                (fact_id, "corrupted stale decoy text", "core"),
                            )
                            k2.store._conn.execute("DELETE FROM beliefs_fts WHERE id = ?", (f"belief-{run_idx}",))
                            k2.store._conn.execute(
                                "INSERT INTO beliefs_fts(id, proposition, source_id) VALUES (?, ?, ?)",
                                (f"belief-{run_idx}", "stale belief decoy", "core"),
                            )

                    # 3. Register a plugin whose hook gets quarantined after 3 transient faults, then self-heals unprompted
                    calls = {"n": 0}

                    def _flaky_hook(payload):
                        calls["n"] += 1
                        if calls["n"] <= 3:
                            raise RuntimeError("transient_fault")
                        return {"ok": True, "val": payload["x"]}

                    k2.plugins.register(PluginManifest("worker", hooks={"ping": _flaky_hook}))
                    for _ in range(3):
                        k2.plugins.dispatch_hook("ping", {"x": 1})
                    self.assertTrue(k2.plugins.status()["worker"]["quarantined"])

                    st2 = k2.load_or_init_state()
                    self.assertEqual(st2.tick, expected_tick, f"run {run_idx} mode {mode}: lost tick")

                    # Also verify perceive() with a stale caller State after fresh disk corruption does not clobber reconstituted tick
                    if run_idx % 5 == 0:
                        stale_st = State(st2.drives, st2.memory_ref, {}, [], 0, st2.seed)
                        state_file.write_text("{corrupt_again", encoding="utf-8")
                        st2 = k2.perceive(stale_st, f"Inspecting {cue}")
                        self.assertEqual(st2.tick, expected_tick)
                    else:
                        st2 = k2.perceive(st2, f"Inspecting {cue}")

                    recs = st2.self_model.get("spontaneous_recollections", [])
                    self.assertTrue(recs and secret in recs[0]["statement"], f"run {run_idx}: FTS5 did not self-heal: {recs}")
                    b_hits = k2.store.search_beliefs(cue)
                    self.assertTrue(b_hits and secret in b_hits[0]["proposition"], f"run {run_idx}: beliefs_fts did not self-heal")
                    self.assertFalse(k2.plugins.status()["worker"]["quarantined"])
                    repaired = k2.plugins.dispatch_hook("ping", {"x": 42})
                    self.assertEqual(repaired["results"][0]["result"], {"ok": True, "val": 42})
                    passes += 1

        # Also verify corrupt state.json with ZERO checkpoints quarantines and recovers cleanly without crashing
        with tempfile.TemporaryDirectory() as td:
            d_root, s_root = Path(td) / "data", Path(td) / "sbx"
            with RuntimeKernel(d_root, s_root, seed=99) as k_init:
                k_init.load_or_init_state()
            (d_root / "state.json").write_text("{corrupt_no_cp", encoding="utf-8")
            with RuntimeKernel(d_root, s_root, seed=99) as k_rec:
                st_rec = k_rec.load_or_init_state()
                self.assertEqual(st_rec.tick, 0)
                self.assertTrue((d_root / "state.json.corrupt").is_file())

        self.assertEqual(passes, 20)

    def test_ablation_without_autopoiesis_fails_on_broken_components(self):
        ablation_fails = 0
        for run_idx in range(20):
            rng = Rng(77_000 + run_idx * 97)
            cue = _rand_tok(rng, "ABL", 6)
            secret = _rand_tok(rng, "SEC", 7)
            with tempfile.TemporaryDirectory() as td:
                d_root, s_root = Path(td) / "data", Path(td) / "sbx"
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k1:
                    st = k1.load_or_init_state()
                    st = k1.step_transaction(
                        st,
                        lambda cur, _ctx: State(cur.drives, cur.memory_ref, cur.self_model, cur.goal_queue, cur.tick + 1, cur.seed),
                        name="warm",
                    )
                    fact_id = k1.remember_fact(st, f"Sector {cue} key is {secret}")

                # Sub-case A: corrupt state.json cannot be loaded without autopoiesis
                (d_root / "state.json").write_text("{BROKEN_JSON", encoding="utf-8")
                with RuntimeKernel(d_root, s_root, seed=run_idx + 1) as k2:
                    k2._autopoiesis_enabled = False
                    with self.assertRaises(Exception):
                        k2.load_or_init_state()

                    # Sub-case B: same-count FTS5 corruption fails recall without autopoiesis
                    with k2.store._conn:
                        k2.store._conn.execute("DELETE FROM memory_facts_fts WHERE id = ?", (fact_id,))
                        k2.store._conn.execute(
                            "INSERT INTO memory_facts_fts(id, statement, source) VALUES (?, ?, ?)",
                            (fact_id, "corrupted stale decoy", "core"),
                        )
                    st_after = k2.perceive(st, f"Inspecting {cue}")
                    self.assertEqual(st_after.self_model.get("spontaneous_recollections"), [])

                    # Sub-case C: quarantined plugin stays quarantined without autopoiesis
                    k2.plugins.register(PluginManifest("worker", hooks={"ping": lambda _p: (_ for _ in ()).throw(RuntimeError("boom"))}))
                    for _ in range(3):
                        k2.plugins.dispatch_hook("ping", {})
                    self.assertTrue(k2.plugins.status()["worker"]["quarantined"])
                    k2.perceive(st_after, "check")
                    self.assertTrue(k2.plugins.status()["worker"]["quarantined"])
                    ablation_fails += 1
        self.assertEqual(ablation_fails, 20)


if __name__ == "__main__":
    unittest.main()
