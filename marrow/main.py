"""Entry point. Contract: contracts/main.md"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from marrow import config
from marrow.body import budget, lifecycle
from marrow.comms.report import digest
from marrow.core.state import State
from marrow.memory import episodic
from marrow.self import docs, journal, narrative
from marrow.hands import checkpoint, rollback
from marrow.storage import atomic_write_text, fsync_directory, mkdir_durable


def main(argv=None):
    # Contract signature: main(argv=None) -> int
    """Tick the organism `ticks` times, print a digest, return an exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    resolved = config.settings()

    seed = resolved["seed"] if args.seed is None else args.seed
    if args.runtime_bench:
        from marrow.runtime.bench import run_benchmarks
        print(json.dumps(run_benchmarks(), indent=2, sort_keys=True))
        return 0
    if args.embodiment_bench:
        from marrow.embodiment.bench import run_benchmarks as run_embodiment_benchmarks
        print(json.dumps(run_embodiment_benchmarks(), indent=2, sort_keys=True))
        return 0
    if args.recover:
        from marrow.runtime.transactions import TransactionCoordinator
        coord = TransactionCoordinator(resolved["data_root"], resolved["sandbox_root"])
        rec = coord.recover()
        _recover_interrupted_transition()
        out = {"status": rec["status"], "checkpoint_id": rec.get("checkpoint_id")}
        print(json.dumps(out, sort_keys=True) if args.json else f"Recovered: {out['status']}")
        return 0
    if args.unified or args.unified_cortex:
        if args.episodes < 1:
            parser.error("--episodes must be >= 1")
        return _run_unified_cortex(args, seed, resolved["data_root"], resolved["sandbox_root"])
    if args.epcp:
        if args.episodes < 1:
            parser.error("--episodes must be >= 1")
        return _run_epcp(args, seed, resolved["data_root"])
    ticks = args.ticks if args.continuous else (
        resolved["ticks"] if args.ticks is None else args.ticks
    )
    if ticks is not None and ticks < 0:
        parser.error("--ticks must be >= 0")
    if args.interval < 0:
        parser.error("--interval must be >= 0")

    state_path = Path(resolved["data_root"]) / "state.json"
    if (Path(resolved["data_root"]) / "txn_intent.json").is_file():
        from marrow.runtime.transactions import TransactionCoordinator
        TransactionCoordinator(resolved["data_root"], resolved["sandbox_root"]).recover()
    _recover_interrupted_transition()
    state = _load_state(state_path, args.seed)
    if state is None:
        state = State(
            drives=config.DEFAULT_DRIVES,
            memory_ref=f"mem:{seed}",
            self_model={},
            goal_queue=[],
            tick=_last_tick(),
            seed=seed,
        )

    completed = 0
    try:
        while ticks is None or completed < ticks:
            transition_checkpoint = checkpoint.save(state)
            checkpoint.protect(transition_checkpoint)
            try:
                transition = lifecycle.advance(state)
            except Exception as exc:
                try:
                    _recover_interrupted_transition()
                except Exception as rollback_exc:
                    print(
                        f"marrow stopped at tick {state.tick + 1}: {exc}; "
                        f"recovery failed: {rollback_exc}",
                        file=sys.stderr,
                    )
                    return 1
                print(f"marrow stopped at tick {state.tick + 1}: {exc}", file=sys.stderr)
                return 1
            successor = transition["state"]
            if transition["kind"] == "rest":
                try:
                    _persist_state(state_path, successor)
                except BaseException as exc:
                    try:
                        _recover_interrupted_transition()
                    except Exception as rollback_exc:
                        print(
                            f"marrow stopped: rest state write failed ({exc}); rollback failed ({rollback_exc})",
                            file=sys.stderr,
                        )
                        return 1
                    if not isinstance(exc, Exception):
                        raise
                    print(f"marrow stopped: rest state write failed: {exc}", file=sys.stderr)
                    return 1
                checkpoint.unprotect(transition_checkpoint)
                state = successor
                if args.continuous:
                    _progress("rest", state)
                    time.sleep(args.interval)
                continue

            try:
                episode = episodic.tail(1)[0]
                _persist_state(state_path, successor)
                _record(episode)
                fsync_directory(state_path.parent)
            except BaseException as exc:
                rollback_error = None
                try:
                    _recover_interrupted_transition()
                except Exception as rollback_exc:
                    rollback_error = rollback_exc
                if not isinstance(exc, Exception):
                    if rollback_error is not None:
                        raise RuntimeError(
                            f"interrupted tick rollback failed: {rollback_error}"
                        ) from exc
                    raise
                detail = f"tick commit failed at tick {successor.tick}: {exc}"
                if rollback_error is not None:
                    detail += f"; rollback failed: {rollback_error}"
                print(f"marrow stopped: {detail}", file=sys.stderr)
                return 1
            checkpoint.unprotect(transition_checkpoint)
            state = successor
            completed += 1
            if args.continuous:
                _progress("tick", state)
                time.sleep(args.interval)
    except KeyboardInterrupt:
        if not args.continuous:
            raise

    written = None
    if args.docs is not None:
        written = _write(Path(args.docs), docs.render(state))

    if args.json:
        print(
            json.dumps(
                {
                    "tick": state.tick,
                    "seed": state.seed,
                    "goal": state.goal_queue[0]["id"] if state.goal_queue else None,
                    "drives": state.drives,
                    "observations": state.self_model.get("observations", 0),
                    "docs": written,
                },
                sort_keys=True,
            )
        )
    else:
        print(digest(state))
    return 0


def _parser():
    parser = argparse.ArgumentParser(
        prog="marrow",
        description="Run the Marrow organism for a while, then print what it is doing.",
    )
    parser.add_argument("--ticks", type=int, default=None,
                        help="ticks to run (default: MARROW_TICKS or %d)" % config.DEFAULT_TICKS)
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for the run (default: MARROW_SEED or %d)" % config.DEFAULT_SEED)
    parser.add_argument("--docs", nargs="?", const="docs/STATE.md", default=None, metavar="PATH",
                        help="write generated documentation to PATH (default docs/STATE.md)")
    parser.add_argument("--json", action="store_true", help="print a JSON summary instead of the digest")
    parser.add_argument("--continuous", action="store_true",
                        help="keep waking until interrupted (combine with --ticks to cap cycles)")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="seconds between continuous transitions (default 1)")
    organism_modes = parser.add_mutually_exclusive_group()
    organism_modes.add_argument(
        "--epcp",
        action="store_true",
        help="run CognitiveOrganism with the EPCP planner in a consequential arena",
    )
    organism_modes.add_argument(
        "--unified",
        action="store_true",
        help="run CognitiveOrganism with the UnifiedActiveInferencePlanner in a consequential arena",
    )
    organism_modes.add_argument(
        "--unified-cortex",
        action="store_true",
        help="run the Phase 3-6 UnifiedOrganism across a consequential arena",
    )
    parser.add_argument("--env", choices=("causal_lab", "catalyst_lab", "code_arena", "social_arena", "scienceworld", "embodiment_world"),
                        default="causal_lab", help="consequential arena for --epcp/--unified/--unified-cortex (default: causal_lab)")
    parser.add_argument("--episodes", type=int, default=5,
                        help="number of --epcp training episodes to run before consolidating (default: 5)")
    parser.add_argument("--db", default=None,
                        help="optional SQLite path for --epcp (default: $MARROW_DATA/marrow.db)")
    parser.add_argument("--runtime-bench", action="store_true",
                        help="run Phase 1 Core Runtime micro/macro benchmarks and print JSON")
    parser.add_argument("--embodiment-bench", action="store_true",
                        help="run Phase 2 Embodiment benchmarks and print JSON")
    parser.add_argument("--recover", action="store_true",
                        help="execute 2PC intent and protected-checkpoint crash recovery and exit")
    return parser


def _build_arena(env_name):
    from marrow.envs.catalyst_lab import CatalystLabEnv
    from marrow.envs.causal_lab import CausalLabEnv
    from marrow.envs.code_arena import CodeArenaEnv
    from marrow.envs.social_arena import SocialArenaEnv

    if env_name == "causal_lab":
        return CausalLabEnv(step_limit=20)
    if env_name == "catalyst_lab":
        return CatalystLabEnv(step_limit=20)
    if env_name == "code_arena":
        return CodeArenaEnv(step_limit=15)
    if env_name == "social_arena":
        return SocialArenaEnv(step_limit=15)
    if env_name == "embodiment_world":
        from marrow.embodiment.world import EmbodimentEnv
        return EmbodimentEnv(step_limit=30)
    from marrow.envs.scienceworld_env import ScienceWorldConsequentialEnv
    return ScienceWorldConsequentialEnv(step_limit=30)


def _run_unified_cortex(args, seed, data_root, sandbox_root):
    from marrow.unified_organism import UnifiedOrganism

    mode = "unified" if getattr(args, "unified", False) else "unified-cortex"
    uc_data = Path(f"{args.db}.runtime") if args.db else Path(data_root) / "unified_cortex"
    uc_sandbox = Path(f"{args.db}.sandbox") if args.db else Path(sandbox_root) / "unified_cortex"
    env = _build_arena(args.env)
    try:
        with UnifiedOrganism(data_root=uc_data, sandbox_root=uc_sandbox, seed=seed) as uo:
            state = uo.load_or_init_state()
            results = []
            for v in range(args.episodes):
                ep = uo.run_episode(env, episode_idx=v, state=state, regime="train", seed=seed)
                state = ep["state"]
                results.append(ep)
            last_summary = results[-1]["summary"]
            summary = {
                "mode": mode,
                "env": args.env,
                "seed": seed,
                "episodes": len(results),
                "mean_score": round(sum(r.get("external_score", r["total_reward"]) for r in results) / len(results), 4),
                "mean_reward": round(sum(r["total_reward"] for r in results) / len(results), 4),
                "solved": sum(1 for r in results if r["solved"]),
                "destroyed": sum(1 for r in results if r.get("destroyed", False)),
                "veto_count": sum(r["veto_count"] for r in results),
                "skills": len(uo._skills),
                "hypotheses": uo.world_model.hypotheses.summary()["hypothesis_count"],
                "ticks": state.tick,
                "memory": last_summary["memory"],
                "learning": last_summary["learning"],
            }
            if args.json:
                print(json.dumps(summary, sort_keys=True))
            else:
                print(
                    f"Unified {args.env}: {summary['episodes']} episodes, "
                    f"mean_score={summary['mean_score']}, solved={summary['solved']}, "
                    f"destroyed={summary['destroyed']}, vetoes={summary['veto_count']}, ticks={summary['ticks']}."
                )
    finally:
        env.close()
    return 0


def _run_epcp(args, seed, data_root):
    from marrow.epistemic.organism import CognitiveOrganism

    env = _build_arena(args.env)

    mode = "unified" if getattr(args, "unified", False) else "epcp"
    db_path = Path(args.db) if args.db else Path(data_root) / "marrow.db"
    try:
        with CognitiveOrganism(db_path=db_path, seed=seed, planner_mode=mode) as org:
            results = [
                org.run_episode(env, variation=v, regime="train", learn=True)
                for v in range(args.episodes)
            ]
            con = org.consolidate()
            summary = {
                "mode": mode,
                "env": args.env,
                "seed": seed,
                "episodes": len(results),
                "mean_score": round(sum(r["external_score"] for r in results) / len(results), 4),
                "solved": sum(1 for r in results if r["solved"]),
                "destroyed": sum(1 for r in results if r["destroyed"]),
                "skills": con["skills_count"],
                "hypotheses": con["hypothesis_summary"]["hypothesis_count"],
            }
            if args.json:
                print(json.dumps(summary, sort_keys=True))
            else:
                print(
                    f"EPCP {args.env}: {summary['episodes']} episodes, "
                    f"mean_score={summary['mean_score']}, solved={summary['solved']}, "
                    f"destroyed={summary['destroyed']}, skills={summary['skills']}."
                )
    finally:
        env.close()
    return 0


def _last_tick():
    """Continue the organism's numbering after a restart.

    The tick counter resumes from the durable log so a second run is the same
    organism's next cycle rather than a second childhood: journal entries are
    one per cycle, and restarting at zero would collide with them.
    """
    entries = episodic.tail(1)
    return entries[0]["t"] if entries else 0


def _recover_interrupted_transition():
    """Undo checkpoints newer than the protected pre-transition recovery point."""
    recovery_id = checkpoint.protected()
    if recovery_id is None:
        return
    recovery_number = int(recovery_id.split("-", 1)[1])
    newer = [
        checkpoint_id
        for checkpoint_id in checkpoint.list()
        if int(checkpoint_id.split("-", 1)[1]) >= recovery_number
    ]
    for checkpoint_id in reversed(newer):
        try:
            rollback.undo(checkpoint_id)
        except KeyError:
            continue
    if checkpoint.protected() is not None:
        raise RuntimeError(f"recovery checkpoint {recovery_id} was not consumed")


def _load_state(path, requested_seed):
    """Load the last committed successor, or return None before the first run."""
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or set(payload) != {
            "drives", "memory_ref", "self_model", "goal_queue", "tick", "seed"
        }:
            raise ValueError("state record must contain exactly the six State fields")
        state = State(**payload)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"durable state at {path} is invalid: {exc}") from exc
    if requested_seed is not None and state.seed != requested_seed:
        raise ValueError(
            f"durable state seed {state.seed} differs from requested seed {requested_seed}"
        )
    return state


def _persist_state(path, state):
    """Atomically replace the durable record with a JSON copy of `state`."""
    payload = {
        name: getattr(state, name)
        for name in ("drives", "memory_ref", "self_model", "goal_queue", "tick", "seed")
    }
    _write(path, json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True))


def _progress(kind, state):
    print(json.dumps({"event": kind, "tick": state.tick,
                      "goal": state.goal_queue[0]["id"] if state.goal_queue else None,
                      "energy": state.drives.get("energy"),
                      "budget": budget.remaining()},
                     sort_keys=True), flush=True)


def _record(episode):
    """Close the wake cycle: one journal entry and one line of narrative."""
    body = episode["body"]
    journal.write(
        {
            "tick": episode["t"],
            "summary": (
                f"goal {body['goal']}, {body['steps']} steps, "
                f"committed={body['committed']}, mood {body['affect']}"
            ),
        }
    )
    narrative.append(
        {
            "t": episode["t"],
            "kind": "tick",
            "text": f"I worked on {body['goal']} and committed {body['committed']}.",
        }
    )


def _write(path, text):
    """Write `text` to `path` atomically; returns the path as a string."""
    atomic_write_text(path, text)
    return str(path)


if __name__ == "__main__":
    sys.exit(main())
