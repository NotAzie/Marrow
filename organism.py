#!/usr/bin/env python3
"""ORGANISM v0 - a persistent, sandboxed, checkpointed artificial organism.

Python 3.11+, standard library only. Every random choice flows through one seeded RNG.
Run:  python organism.py --root ./sbx --seed 7 --ticks 200 --demo-world
"""
from __future__ import annotations
import argparse, base64, copy, dataclasses, hashlib, json, math, os, random, re, signal, sys, time, types
from dataclasses import dataclass, field
from pathlib import PurePosixPath

# ================================ 1. CONSTANTS ================================
SEED_DEFAULT = 1337
DRIVES = ("energy", "novelty", "competence", "prediction_error", "contact")
SETPOINT = {"energy": 0.7, "novelty": 0.5, "competence": 0.6, "prediction_error": 0.2, "contact": 0.5}
DECAY = {"energy": -0.004, "novelty": -0.02, "competence": -0.004, "prediction_error": 0.01, "contact": -0.012}
LOWER_IS_BETTER = frozenset({"prediction_error"})
KIND_DRIVE = {"practice": "competence", "explore": "novelty", "respond": "contact"}   # prediction_error has no goal kind
KINDS = tuple(KIND_DRIVE)
REVERSIBILITY = {"practice": 1.0, "explore": 1.0, "respond": 0.9}
BASE_COST = {"practice": 2.0, "explore": 1.5, "respond": 1.5}
BASE_LP = {"practice": 0.30, "explore": 0.20, "respond": 0.25}
TICK_COST, ACTION_COST, IDLE_COST, SLEEP_COST = 1.0, 0.5, 0.25, 1.0
ENERGY_PER_COST = 0.02
SURPRISE_EMA, NOVELTY_GAIN, CONTACT_GAIN, COMPETENCE_PULL = 0.15, 0.15, 0.25, 0.5
QUEUE_K, GOAL_POOL_MAX = 3, 12
DEMOTE_N, DEMOTE_FACTOR, MAX_DEMOTIONS, PROGRESS_EPS, SUPPRESS_TICKS = 4, 0.5, 3, 1e-3, 30
FAMILIES = ("linear", "quadratic", "geometric", "fibonacci")
STRATEGIES = ("last_diff", "second_diff", "ratio", "fib", "repeat")
N_GIVEN, N_PREDICT, MIN_ACCURACY = 6, 3, 0.66
RECENT_WINDOW, PROMOTE_STREAK = 6, 3
SLEEP_ENERGY, SLEEP_MIN_GAP, EPISODIC_KEEP, EPISODIC_TARGET, EPISODIC_CAP = 0.25, 10, 6, 12, 80
BUDGET_CAP, TICK_TIMEOUT_S = 400.0, 5.0
REPEAT_R, REPEAT_NOPROGRESS, PIN_WINDOW = 4, 16, 30
WRITE_ROOTS, READ_ROOTS = ("workspace", "outbox"), ("workspace", "outbox", "inbox")
SPEC_TYPES = frozenset({"penalize_strategy", "ban_signature", "raise_cost_estimate", "suppress_kind"})

# ============================== 2. STATE SCHEMA ===============================
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x

def sha8(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:8]

def fresh_priors():
    return {"lp": dict(BASE_LP), "cost": dict(BASE_COST), "calib": {k: 0.5 for k in KINDS},
            "strat": {f: {s: [0.0, 0.0] for s in STRATEGIES} for f in FAMILIES}}

@dataclass
class State:  # Everything the organism is, minus the RNG and the files. JSON-round-trippable.
    tick: int = 0
    drives: dict = field(default_factory=lambda: {"energy": 0.9, "novelty": 0.4, "competence": 0.0,
                                                  "prediction_error": 0.3, "contact": 0.4})
    goals: list = field(default_factory=list)       # goal pool (dicts)
    queue: list = field(default_factory=list)       # ids of top-k goals, best first
    episodic: list = field(default_factory=list)    # raw per-attempt records
    semantic: dict = field(default_factory=lambda: {"kind_stats": {}, "seen_ext": [], "answered": [], "sleeps": 0})
    priors: dict = field(default_factory=fresh_priors)
    rules: dict = field(default_factory=lambda: {"penalty": {}, "bans": [], "cost_mult": {}, "suppress": {}})
    level: int = 0                                  # curriculum level (index into FAMILIES)
    recent: list = field(default_factory=list)      # recent verified outcomes at this level
    skill: float = 0.0
    spent: float = 0.0
    next_id: int = 1
    last_sleep: int = -SLEEP_MIN_GAP
    authored: list = field(default_factory=list)    # paths the organism itself wrote
    watch: dict = field(default_factory=lambda: {"sigs": [], "shapes": [], "noprog": 0, "pin": {}})

    def to_dict(self):
        return copy.deepcopy(dataclasses.asdict(self))
    @classmethod
    def from_dict(cls, d):
        return cls(**copy.deepcopy(d))

# ==================================== 3. RNG ==================================
class RNG:
    def __init__(self, seed):
        self.seed, self._r, self.draws = int(seed), random.Random(int(seed)), 0
    def random(self):
        self.draws += 1
        return self._r.random()
    def randint(self, a, b):
        return a + min(b - a, int(self.random() * (b - a + 1)))
    def dump(self):
        v, internal, g = self._r.getstate()
        return {"seed": self.seed, "draws": self.draws, "v": v, "internal": list(internal), "g": g}
    def load(self, d):
        self.seed, self.draws = d["seed"], d["draws"]
        self._r.setstate((d["v"], tuple(d["internal"]), d["g"]))

# ================================= 4. CHECKPOINT ==============================
class CheckpointCorrupt(Exception): pass

def atomic_write(path, data: bytes, tmpdir):
    tmp = os.path.join(tmpdir, os.path.basename(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

class Checkpointer:
    KEEP = 8
    def __init__(self, directory):
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
    def _files(self):
        return sorted(f for f in os.listdir(self.dir) if f.startswith("ckpt_") and f.endswith(".json"))
    def save(self, state: State, rng: RNG, label: str) -> str:
        files = self._files()
        seq = int(files[-1][5:11]) + 1 if files else 1
        body = json.dumps({"state": state.to_dict(), "rng": rng.dump(), "label": label}, sort_keys=True)
        doc = json.dumps({"sha": hashlib.sha256(body.encode()).hexdigest(), "body": body})
        path = os.path.join(self.dir, f"ckpt_{seq:06d}.json")
        atomic_write(path, doc.encode(), self.dir)
        for old in self._files()[:-self.KEEP]:
            os.remove(os.path.join(self.dir, old))
        return path
    def load(self, path):
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        if hashlib.sha256(doc["body"].encode()).hexdigest() != doc["sha"]:
            raise CheckpointCorrupt(path)
        d = json.loads(doc["body"])
        return State.from_dict(d["state"]), d["rng"], d["label"]
    def load_latest(self):
        for name in reversed(self._files()):
            path = os.path.join(self.dir, name)
            try:
                return (*self.load(path), path)
            except (CheckpointCorrupt, ValueError, KeyError):
                continue
        return None

# ============================== 5. LOGGER + LEDGER ============================
class Logger:
    # JSONL event log; no wall-clock time is written, so logs are reproducible
    def __init__(self, path):
        self.path = path
    def event(self, tick, kind, data=None):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"tick": tick, "ev": kind, "data": data or {}}, sort_keys=True) + "\n")

class Ledger:  # Append-only failure ledger. Each entry: cause + machine-applicable spec change, hash-chained.
    def __init__(self, path):
        self.path = path
    def _lines(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return [ln.rstrip("\n") for ln in f if ln.strip()]
    def append(self, tick, goal_id, kind, cause, spec_change):
        if not str(cause).strip():
            raise ValueError("ledger entry needs a cause")
        if not isinstance(spec_change, dict) or spec_change.get("type") not in SPEC_TYPES:
            raise ValueError("ledger entry needs a valid spec_change")
        lines = self._lines()
        prev = hashlib.sha256(lines[-1].encode()).hexdigest() if lines else "0" * 64
        entry = {"id": len(lines) + 1, "tick": tick, "goal": goal_id, "kind": kind,
                 "cause": cause, "spec_change": spec_change, "prev": prev}
        with open(self.path, "a", encoding="utf-8") as f:  # append mode only: never rewritten
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry
    def entries(self):
        return [json.loads(ln) for ln in self._lines()]
    def verify_chain(self):
        prev = "0" * 64
        for ln in self._lines():
            if json.loads(ln)["prev"] != prev:
                return False
            prev = hashlib.sha256(ln.encode()).hexdigest()
        return True

# ================================== 6. DRIVES =================================
def decay_drives(drives):
    for n in DRIVES:
        drives[n] = clamp(drives[n] + DECAY[n])
    return drives

def pressure(name, level):
    sp = SETPOINT[name]
    if name in LOWER_IS_BETTER:
        return clamp((level - sp) / (1.0 - sp))
    return clamp((sp - level) / sp)

def pressures(drives):
    return {n: pressure(n, drives[n]) for n in DRIVES}

def affect(drives):
    """Pure function of the drive vector -> (valence, arousal, dominant drive, label)."""
    p = pressures(drives)
    mean = sum(p.values()) / len(DRIVES)
    dom = max(DRIVES, key=lambda n: (p[n], -DRIVES.index(n)))
    arousal = p[dom]
    label = "content" if arousal < 0.15 else ("distressed:" if mean > 0.5 else "seeking:") + dom
    return {"valence": round(1.0 - 2.0 * mean, 6), "arousal": round(arousal, 6),
            "dominant": dom if arousal > 0 else "none", "label": label}

def should_sleep(st):
    e, gap = st.drives["energy"], st.tick - st.last_sleep
    return e <= 0.02 or (e < SLEEP_ENERGY and gap >= SLEEP_MIN_GAP)

def sleep_pass(st, ckpt, rng, log):
    """Compress episodic -> semantic, prune, rewrite priors, relax penalties. Checkpointed before and after."""
    ckpt.save(st, rng, "sleep_pre")
    ks = st.semantic["kind_stats"]
    fresh = [e for e in st.episodic if not e.get("folded")]
    rec = {}
    for e in fresh:
        s = ks.setdefault(e["kind"], {"n": 0, "ok": 0, "cost": 0.0, "gain": 0.0})
        s["n"] += 1
        s["ok"] += int(e["ok"])
        r = rec.setdefault(e["kind"], [0, 0])
        r[0], r[1] = r[0] + int(e["ok"]), r[1] + 1
        s["cost"] = round(s["cost"] + e["cost"], 6)
        s["gain"] = round(s["gain"] + e["gain"], 6)
    st.episodic = [dict(e, folded=True) for e in st.episodic[-EPISODIC_KEEP:]]
    for k, (o, n) in rec.items():   # forecast calibration: move expected success toward observed rate
        if n >= 3 and k in st.priors["calib"]:
            st.priors["calib"][k] = round(0.5 * st.priors["calib"][k] + 0.5 * o / n, 6)
    for k, s in ks.items():  # rewrite lp/cost priors from the compressed semantic record
        if s["n"] >= 3 and k in st.priors["lp"]:
            st.priors["lp"][k] = round(clamp(0.5 * st.priors["lp"][k] + 0.5 * s["gain"] / s["n"], 0.02, 1.0), 6)
            st.priors["cost"][k] = round(0.5 * st.priors["cost"][k] + 0.5 * s["cost"] / s["n"], 6)
    for fam in st.priors["strat"].values():  # forgetting: shrink counts, keep means
        for s in fam:
            fam[s] = [round(fam[s][0] * 0.9, 6), round(fam[s][1] * 0.9, 6)]
    r = st.rules
    r["penalty"] = {k: round(v * 1.5, 6) for k, v in r["penalty"].items() if v * 1.5 < 1.0}
    r["cost_mult"] = {k: round(1 + (v - 1) * 0.5, 6) for k, v in r["cost_mult"].items() if v > 1.01}
    r["suppress"] = {k: v for k, v in r["suppress"].items() if v > st.tick}
    restore = 0.15 + 0.35 * min(1.0, len(fresh) / EPISODIC_TARGET)
    st.drives["energy"] = clamp(st.drives["energy"] + restore)
    st.last_sleep = st.tick
    st.semantic["sleeps"] += 1
    ckpt.save(st, rng, "sleep_post")
    log.event(st.tick, "sleep", {"folded": len(fresh), "restore": round(restore, 6)})

# ============================== 7. GOAL GENERATOR =============================
def sequence_terms(family, p, n):
    """World rule for the practice curriculum. Pure; used by the goal generator and the verifier."""
    if family == "linear":
        return [p["a"] + p["d"] * i for i in range(n)]
    if family == "quadratic":
        return [p["a"] + p["b"] * i + p["c"] * i * i for i in range(n)]
    if family == "geometric":
        return [p["a"] * p["r"] ** i for i in range(n)]
    if family == "fibonacci":
        xs = [p["x0"], p["x1"]]
        while len(xs) < n:
            xs.append(xs[-1] + xs[-2])
        return xs[:n]
    raise ValueError(f"unknown family {family!r}")

def make_task(level, rng):
    fam = FAMILIES[level]
    if fam == "linear":
        p = {"a": rng.randint(-9, 9), "d": rng.randint(1, 7)}
    elif fam == "quadratic":
        p = {"a": rng.randint(-5, 5), "b": rng.randint(-4, 4), "c": rng.randint(1, 3)}
    elif fam == "geometric":
        p = {"a": rng.randint(1, 3), "r": rng.randint(2, 3)}
    else:
        p = {"x0": rng.randint(1, 5), "x1": rng.randint(1, 5)}
    terms = sequence_terms(fam, p, N_GIVEN + N_PREDICT)
    public = {"family": fam, "given": terms[:N_GIVEN], "n_predict": N_PREDICT}   # no params, no answers
    criteria = {"kind": "practice", "family": fam, "params": p, "n_given": N_GIVEN,
                "n_predict": N_PREDICT, "min_accuracy": MIN_ACCURACY}
    return public, criteria

def progress_of(st, g):
    k = g["kind"]
    if k == "practice":
        return st.skill
    if k == "explore":
        return float(len(st.semantic["seen_ext"]))
    return 1.0 if g["key"] in st.semantic["answered"] else 0.0   # respond

class GoalGenerator:
    @staticmethod
    def external_targets(st, sb):
        out = []
        for rel in sb.listing("inbox") + sb.listing("workspace"):
            if rel not in st.authored and sha8(sb.read(rel)) not in st.semantic["seen_ext"]:
                out.append(rel)
        return out

    @staticmethod
    def suppressed(st, kind, key):
        s = st.rules["suppress"]
        return max(s.get(kind, -1), s.get(f"{kind}:{key}", -1)) > st.tick
    @staticmethod
    def candidates(st, sb):
        c = [("practice", "skill")]
        if GoalGenerator.external_targets(st, sb):
            c.append(("explore", "ext"))
        for rel in sb.listing("inbox"):
            name = rel.split("/", 1)[1]
            if name.startswith("msg_") and name not in st.semantic["answered"] and not sb.exists("outbox/reply_" + name):
                c.append(("respond", name))
        return [(k, key) for k, key in c if not GoalGenerator.suppressed(st, k, key)]

    @staticmethod
    def score(st, g, rng=None):
        """learning_progress * reversibility / cost, damped by 0.5**demotions."""
        k = g["kind"]
        p = pressure(KIND_DRIVE[k], st.drives[KIND_DRIVE[k]])
        lp = st.priors["lp"][k] * (0.25 + p) * (0.25 + st.priors["calib"].get(k, 0.5))
        cost = max(0.1, st.priors["cost"][k] * st.rules["cost_mult"].get(k, 1.0))
        s = lp * REVERSIBILITY[k] / cost * (DEMOTE_FACTOR ** g["demotions"])
        return s + (rng.random() * 1e-9 if rng else 0.0)   # rng only breaks ties

    @staticmethod
    def requeue(st):
        st.goals.sort(key=lambda g: (-g["score"], g["id"]))
        st.queue = [g["id"] for g in st.goals[:QUEUE_K]]
    @staticmethod
    def refresh(st, sb, rng):
        live = set(GoalGenerator.candidates(st, sb))
        st.goals = [g for g in st.goals if (g["kind"], g["key"]) in live]   # drops finished/stale/suppressed
        have = {(g["kind"], g["key"]) for g in st.goals}
        for kind, key in sorted(live):
            if (kind, key) not in have and len(st.goals) < GOAL_POOL_MAX:
                st.goals.append({"id": f"g{st.next_id}", "kind": kind, "key": key, "score": 0.0,
                                 "progress": None, "flat": 0, "demotions": 0, "attempts": 0})
                st.next_id += 1
        for g in st.goals:
            g["score"] = GoalGenerator.score(st, g, rng)
        GoalGenerator.requeue(st)

    @staticmethod
    def demote(st, g):
        g["demotions"] += 1
        g["flat"] = 0
        if g["demotions"] >= MAX_DEMOTIONS:   # chronic staller: drop and cool down
            st.rules["suppress"][f"{g['kind']}:{g['key']}"] = st.tick + SUPPRESS_TICKS
            st.goals = [x for x in st.goals if x["id"] != g["id"]]
            GoalGenerator.requeue(st)
            return "dropped"
        g["score"] = GoalGenerator.score(st, g)   # re-score with the new demotion factor
        GoalGenerator.requeue(st)
        return "demoted"

    @staticmethod
    def observe(st, g, value):
        """Feed one progress observation. DEMOTE_N consecutive flat observations demote the goal."""
        prev, g["progress"] = g["progress"], value
        g["flat"] = 0 if prev is None or abs(value - prev) >= PROGRESS_EPS else g["flat"] + 1
        return GoalGenerator.demote(st, g) if g["flat"] >= DEMOTE_N else "ok"

    @staticmethod
    def attempt_spec(st, g, sb, rng):
        """-> (public spec for the planner, acceptance criteria for the verifier)."""
        k = g["kind"]
        if k == "practice":
            return make_task(st.level, rng)
        if k == "explore":
            targets = GoalGenerator.external_targets(st, sb)[:5]
            facts = [{"path": t, "size": len(sb.read(t)), "sha8": sha8(sb.read(t))} for t in targets]
            return {"targets": targets}, {"kind": k, "targets": facts}
        rel, data = "inbox/" + g["key"], sb.read("inbox/" + g["key"])   # respond
        reply = "outbox/reply_" + g["key"]
        return ({"message": rel, "reply_path": reply},
                {"kind": k, "reply_path": reply, "name": g["key"], "sha8": sha8(data), "bytes": len(data),
                 "words": len(data.decode("utf-8", "replace").split()), "min_len": 24})

# =================================== 8. PLANNER ===============================
STRAT_FN = {
    "last_diff": lambda h: h[-1] + (h[-1] - h[-2]),
    "second_diff": lambda h: h[-1] + (h[-1] - h[-2]) + ((h[-1] - h[-2]) - (h[-2] - h[-3])),
    "ratio": lambda h: h[-1] * (h[-1] // h[-2]) if h[-2] and h[-1] % h[-2] == 0 else (_ for _ in ()).throw(ValueError()),
    "fib": lambda h: h[-1] + h[-2],
    "repeat": lambda h: h[-1],
}

class Planner:  # Expands one goal into an action sequence. Sees only the public spec, never the criteria.
    @staticmethod
    def predict(strategy, given, n):
        h, out = list(given), []
        for _ in range(n):
            try:
                x = STRAT_FN[strategy](h)
            except (ValueError, IndexError, ZeroDivisionError):
                x = h[-1]
            h.append(x)
            out.append(x)
        return out

    @staticmethod
    def choose_strategy(fam, ctx):
        table, pen = ctx["priors"]["strat"][fam], ctx["rules"]["penalty"]
        ws = [math.exp((table[s][0] + 1) / (table[s][1] + 2) * pen.get(f"{fam}|{s}", 1.0) / ctx["temperature"])
              for s in STRATEGIES]
        r, acc = ctx["rng"].random() * sum(ws), 0.0
        for s, w in zip(STRATEGIES, ws):
            acc += w
            if r <= acc:
                return s
        return STRATEGIES[-1]

    @staticmethod
    def plan(kind, public, ctx):
        plan = getattr(Planner, "_plan_" + kind)(public, ctx)
        plan["goal_id"], plan["kind"] = ctx["goal_id"], kind
        return plan

    @staticmethod
    def _plan_practice(public, ctx):
        fam, t = public["family"], ctx["tick"]
        strat = Planner.choose_strategy(fam, ctx)
        preds = Planner.predict(strat, public["given"], public["n_predict"])
        art = f"workspace/pred_{ctx['goal_id']}_{t}.json"
        return {"artifact": art, "meta": {"family": fam, "strategy": strat}, "actions": [
            {"op": "write", "path": art, "content": json.dumps({"predictions": preds}, sort_keys=True)},
            {"op": "append", "path": "workspace/practice_log.txt", "content": f"t={t} {fam} {strat} {preds}\n"}]}

    @staticmethod
    def _plan_explore(public, ctx):
        lines = []
        for rel in public["targets"]:
            data = ctx["reader"](rel)
            lines.append(f"{rel} {len(data)} {sha8(data)}")
        art = f"workspace/survey_{ctx['tick']}.txt"
        return {"artifact": art, "meta": {}, "actions": [{"op": "write", "path": art, "content": "\n".join(lines) + "\n"}]}

    @staticmethod
    def _plan_respond(public, ctx):
        data = ctx["reader"](public["message"])
        words, name = data.decode("utf-8", "replace").split(), public["message"].split("/", 1)[1]
        body = (f"ACK {name} sha8={sha8(data)} bytes={len(data)} words={len(words)}\n"
                f"Received. Opening words: {' '.join(words[:6])}\n")
        return {"artifact": public["reply_path"], "meta": {},
                "actions": [{"op": "write", "path": public["reply_path"], "content": body}]}

    @staticmethod
    def dry_run(plan, sb):
        """Trace of what execution would do. Validates every path; mutates nothing."""
        out = [f"DRYRUN goal={plan.get('goal_id', '?')} kind={plan['kind']} actions={len(plan['actions'])}"]
        for i, a in enumerate(plan["actions"]):
            if a.get("op") not in ("write", "append", "delete"):
                raise SandboxViolation(f"unknown op {a.get('op')!r}")
            full = sb.resolve(a["path"], write=True)
            data = a.get("content", "").encode()
            out.append(f"{i}: {a['op'].upper()} {a['path']} ({'exists' if os.path.exists(full) else 'new'}, "
                       f"{len(data)}B, sha8={sha8(data)})")
        out.append(f"ARTIFACT {plan['artifact']}")
        return out

# ================================== 9. VERIFIER ===============================
# Pure functions of (artifact, criteria). No access to planner, state, files or clock.
def _v_practice(path, content, c):
    preds = json.loads(content)["predictions"]
    if (not isinstance(preds, list) or len(preds) != c["n_predict"]
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in preds)):
        return False, "predictions must be list[int] of length n_predict"
    truth = sequence_terms(c["family"], c["params"], c["n_given"] + c["n_predict"])[c["n_given"]:]
    hits = sum(1 for a, b in zip(preds, truth) if a == b)
    return hits / len(truth) >= c["min_accuracy"], f"accuracy {hits}/{len(truth)} (need >= {c['min_accuracy']})"

def _v_explore(path, content, c):
    want = sorted(f"{t['path']} {t['size']} {t['sha8']}" for t in c["targets"])
    got = sorted(content.splitlines())
    if want != got:
        return False, f"survey mismatch: missing={sorted(set(want) - set(got))} extra={sorted(set(got) - set(want))}"
    return True, "survey matches ground truth"

def _v_respond(path, content, c):
    head = f"ACK {c['name']} sha8={c['sha8']} bytes={c['bytes']} words={c['words']}"
    if path != c["reply_path"]:
        return False, "reply written to wrong path"
    if not content.startswith(head + "\n") or len(content) < c["min_len"]:
        return False, "reply does not acknowledge the message digest/size/words"
    return True, "reply acknowledges message"

_VERIFIERS = types.MappingProxyType({"practice": _v_practice, "explore": _v_explore, "respond": _v_respond})

def verify(artifact, criteria):
    """artifact={'path','content'}, criteria=dict -> (passed, reason). Never raises."""
    try:
        return _VERIFIERS[criteria["kind"]](artifact["path"], artifact["content"], criteria)
    except (KeyError, ValueError, TypeError, IndexError) as e:
        return False, f"malformed artifact or criteria: {type(e).__name__}: {e}"

# ================================= 10. EXECUTOR ===============================
class SandboxViolation(Exception): pass

class Sandbox:  # One directory. Flat namespace: <dir>/<file>. Writes only to workspace/ and outbox/.
    def __init__(self, root):
        self.root = os.path.realpath(root)
        for d in ("workspace", "inbox", "outbox", ".meta/journal", ".meta/ckpt", ".meta/tmp"):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)
    def resolve(self, rel, write=False):
        if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel or os.path.isabs(rel):
            raise SandboxViolation(f"bad path {rel!r}")
        parts = PurePosixPath(rel).parts
        if len(parts) != 2 or any(p in (".", "..") or p.startswith(".") for p in parts):
            raise SandboxViolation(f"path must be <dir>/<file>: {rel!r}")
        if parts[0] not in (WRITE_ROOTS if write else READ_ROOTS):
            raise SandboxViolation(f"{'write' if write else 'read'} outside allowed dirs: {rel!r}")
        full = os.path.realpath(os.path.join(self.root, *parts))
        if os.path.commonpath([self.root, full]) != self.root or os.path.dirname(full) != os.path.join(self.root, parts[0]):
            raise SandboxViolation(f"path escapes sandbox: {rel!r}")
        return full
    def read(self, rel):
        with open(self.resolve(rel), "rb") as f:
            return f.read()
    def exists(self, rel):
        return os.path.exists(self.resolve(rel))
    def listing(self, d):
        full = os.path.join(self.root, d)
        return [f"{d}/{n}" for n in sorted(os.listdir(full))
                if not n.startswith(".") and os.path.isfile(os.path.join(full, n)) and not os.path.islink(os.path.join(full, n))]
    def tree_digest(self):
        h = hashlib.sha256()
        for d in WRITE_ROOTS:
            for rel in self.listing(d):
                h.update(rel.encode() + hashlib.sha256(self.read(rel)).digest())
        return h.hexdigest()[:16]

class Executor:  # Applies plans inside the sandbox. Every mutation is journaled BEFORE it happens.
    def __init__(self, sb):
        self.sb = sb
        self.jdir = os.path.join(sb.root, ".meta", "journal")
        self.tmp = os.path.join(sb.root, ".meta", "tmp")
    def _jfiles(self, tick=None):
        return sorted(f for f in os.listdir(self.jdir) if f.startswith("j_") and (tick is None or f[2:10] == f"{tick:08d}"))
    def pending_ticks(self):
        return sorted({int(f[2:10]) for f in self._jfiles()})
    def apply(self, tick, i, a):
        full = self.sb.resolve(a["path"], write=True)
        existed = os.path.exists(full)
        old = self.sb.read(a["path"]) if existed else b""   # (closes its handle)
        entry = {"path": a["path"], "existed": existed, "b64": base64.b64encode(old).decode()}
        atomic_write(os.path.join(self.jdir, f"j_{tick:08d}_{i:03d}.json"), json.dumps(entry).encode(), self.tmp)
        op = a["op"]
        if op == "write":
            atomic_write(full, a["content"].encode(), self.tmp)
        elif op == "append":
            atomic_write(full, old + a["content"].encode(), self.tmp)
        elif op == "delete":
            if existed:
                os.remove(full)
        else:
            raise SandboxViolation(f"unknown op {op!r}")
    def rollback(self, tick):
        for name in reversed(self._jfiles(tick)):
            jpath = os.path.join(self.jdir, name)
            with open(jpath, encoding="utf-8") as f:
                e = json.load(f)
            full = self.sb.resolve(e["path"], write=True)
            if e["existed"]:
                atomic_write(full, base64.b64decode(e["b64"]), self.tmp)
            elif os.path.exists(full):
                os.remove(full)
            os.remove(jpath)
    def commit(self, tick):
        for name in self._jfiles(tick):
            os.remove(os.path.join(self.jdir, name))
    def run(self, tick, plan, trace, criteria, hook):
        """Apply, then hand ONLY (artifact, criteria) to the verifier. Fail -> rollback. Pass -> journal stays
        pending until the organism commits the tick."""
        if not trace:
            raise SandboxViolation("mutation refused: no dry-run trace was emitted")
        if plan["artifact"] not in [a["path"] for a in plan["actions"]]:
            raise SandboxViolation("plan does not produce its declared artifact")
        for i, a in enumerate(plan["actions"]):
            hook()
            self.apply(tick, i, a)
        hook()
        try:
            art = {"path": plan["artifact"], "content": self.sb.read(plan["artifact"]).decode("utf-8", "replace")}
        except FileNotFoundError:
            ok, reason = False, "artifact missing after execution"
        else:
            ok, reason = verify(art, json.loads(json.dumps(criteria)))   # deep copy: nothing shared
        if not ok:
            self.rollback(tick)
        return {"ok": ok, "reason": reason}

def sig_exact(plan):
    return hashlib.sha256(json.dumps(plan["actions"], sort_keys=True).encode()).hexdigest()[:16]

def sig_shape(plan):
    return plan["kind"] + ":" + ",".join(a["op"] + ":" + re.sub(r"\d+", "#", str(a["path"])) for a in plan["actions"])

def plan_cost(plan):
    return TICK_COST + ACTION_COST * len(plan["actions"])

def derive_spec_change(kind, plan, reason, violation=False):
    """Failure -> (cause, spec change that prevents recurrence)."""
    if violation:
        return f"sandbox violation: {reason}", {"type": "ban_signature", "sig": sig_exact(plan)}
    m = plan.get("meta", {})
    if kind == "practice" and m.get("family") and m.get("strategy"):
        return (f"verifier rejected artifact: {reason}",
                {"type": "penalize_strategy", "family": m["family"], "strategy": m["strategy"], "factor": 0.5})
    return f"verifier rejected artifact: {reason}", {"type": "raise_cost_estimate", "kind": kind, "factor": 1.25}

def apply_spec_change(st, ch):
    r, t = st.rules, ch["type"]
    if t == "penalize_strategy":
        key = f"{ch['family']}|{ch['strategy']}"
        r["penalty"][key] = round(max(0.05, r["penalty"].get(key, 1.0) * ch["factor"]), 6)
    elif t == "ban_signature":
        if ch["sig"] not in r["bans"]:
            r["bans"].append(ch["sig"])
    elif t == "raise_cost_estimate":
        r["cost_mult"][ch["kind"]] = round(min(4.0, r["cost_mult"].get(ch["kind"], 1.0) * ch["factor"]), 6)
    elif t == "suppress_kind":
        r["suppress"][ch["kind"]] = max(r["suppress"].get(ch["kind"], -1), ch["until"])

# ================================ 11. TICK LOOP ===============================
def effect_practice(st, plan, ok):
    fam, strat = plan["meta"].get("family"), plan["meta"].get("strategy")
    if fam in st.priors["strat"] and strat in STRATEGIES:
        st.priors["strat"][fam][strat][0] += 1.0 if ok else 0.0
        st.priors["strat"][fam][strat][1] += 1.0
    old = st.skill
    st.recent = (st.recent + [1 if ok else 0])[-RECENT_WINDOW:]
    if len(st.recent) >= PROMOTE_STREAK and all(st.recent[-PROMOTE_STREAK:]) and st.level < len(FAMILIES) - 1:
        st.level, st.recent = st.level + 1, []
    st.skill = round((st.level + (sum(st.recent) / len(st.recent) if st.recent else 0.0)) / len(FAMILIES), 6)
    c = st.drives["competence"]
    st.drives["competence"] = clamp(c + COMPETENCE_PULL * (st.skill - c))
    return clamp(max(0.0, st.skill - old) / 0.1)

def effect_explore(st, public, sb):
    new = []
    for rel in public["targets"]:
        h = sha8(sb.read(rel))
        if h not in st.semantic["seen_ext"]:
            st.semantic["seen_ext"].append(h)
            new.append(h)
    st.drives["novelty"] = clamp(st.drives["novelty"] + NOVELTY_GAIN * len(new))
    return clamp(len(new) / max(1, len(public["targets"])))

class DemoWorld:  # External environment (not part of the organism): drops messages/files via the shared RNG.
    PHRASES = ("hello are you there", "report your status", "what did you learn", "summarise your skills")

    def step(self, tick, sb, rng, log):
        if rng.random() < 0.12:
            inject(sb, f"msg_{tick:05d}.txt", f"{self.PHRASES[rng.randint(0, len(self.PHRASES) - 1)]} (#{tick})")
        if rng.random() < 0.06:
            with open(os.path.join(sb.root, "workspace", f"ext_{tick:05d}.txt"), "w", encoding="utf-8") as f:
                f.write(f"external observation {tick} value={rng.randint(0, 999)}\n")

def inject(sb, name, text):
    with open(os.path.join(sb.root, "inbox", name), "w", encoding="utf-8") as f:
        f.write(text)

class Organism:
    def __init__(self, root, seed=SEED_DEFAULT, world=None, clock=time.monotonic,
                 budget_cap=BUDGET_CAP, tick_timeout=TICK_TIMEOUT_S, use_alarm=False):
        self.sb = Sandbox(root)
        meta = os.path.join(self.sb.root, ".meta")
        self.log, self.ledger = Logger(os.path.join(meta, "log.jsonl")), Ledger(os.path.join(meta, "ledger.jsonl"))
        self.ckpt, self.exe = Checkpointer(os.path.join(meta, "ckpt")), Executor(self.sb)
        self.rng, self.state, self.world, self.cur, self.halted = RNG(seed), State(), world, {}, None
        self.dog = Watchdog(self.sb, budget_cap, tick_timeout, clock, use_alarm)
        self.halt_path = os.path.join(meta, "HALT")
        self.boot()

    def boot(self):
        """Resume from the newest valid checkpoint; reconcile any orphaned journal (2-phase commit)."""
        latest = self.ckpt.load_latest()
        if latest:
            self.state, rngd, _, _ = latest
            self.rng.load(rngd)
        for t in self.exe.pending_ticks():
            if t >= self.state.tick:   # tick never committed in checkpointed state: undo its files
                self.exe.rollback(t)
                self.log.event(self.state.tick, "recover_rollback", {"journal_tick": t})
            else:                      # state already includes this tick: files are committed
                self.exe.commit(t)
        if not latest:
            self.ckpt.save(self.state, self.rng, "genesis")

    def snapshot(self):
        return {"state": self.state.to_dict(), "rng": self.rng.dump(), "tree": self.sb.tree_digest()}
    def tick(self):
        st, self.cur = self.state, {}
        start, t = self.ckpt.save(st, self.rng, "tick_start"), st.tick
        self.dog.begin_tick()
        self.dog.arm()
        pending = None
        try:
            info = self._body()
            st.tick += 1
            self.dog.check(st)
            try:
                self.dog.after_tick(st, info)   # repeated-action/drift bookkeeping lives in checkpointed state
            except WatchdogTrip as trip:
                pending = trip                  # raised only after the tick is committed
            self.ckpt.save(st, self.rng, "tick_end")
            self.exe.commit(t)
        except BaseException:
            self.dog.disarm()
            self._abort(start, t)
            raise
        finally:
            self.dog.disarm()
        if pending:
            raise pending
        return info

    def _abort(self, start_path, t):
        """Crash/trip mid-tick: undo file mutations, restore state+RNG from the tick-start checkpoint."""
        try:
            self.exe.rollback(t)
        finally:
            self.state, rngd, _ = self.ckpt.load(start_path)
            self.rng.load(rngd)

    def _body(self):
        st, rng, sb, log, dog = self.state, self.rng, self.sb, self.log, self.dog
        t = st.tick
        dog.check(st)
        if self.world:
            self.world.step(t, sb, rng, log)
        decay_drives(st.drives)
        aff = affect(st.drives)
        log.event(t, "affect", aff)
        if should_sleep(st):
            dog.check(st, SLEEP_COST)
            st.spent = round(st.spent + SLEEP_COST, 6)
            sleep_pass(st, self.ckpt, rng, log)
            return {"action": "sleep", "sig": None, "shape": None, "gain": 0.0, "kind": None}
        GoalGenerator.refresh(st, sb, rng)
        if not st.queue:
            dog.check(st, IDLE_COST)
            st.spent = round(st.spent + IDLE_COST, 6)
            log.event(t, "idle", {})
            return {"action": "idle", "sig": None, "shape": None, "gain": 0.0, "kind": None}
        g = next(x for x in st.goals if x["id"] == st.queue[0])
        public, criteria = GoalGenerator.attempt_spec(st, g, sb, rng)
        ctx = {"priors": st.priors, "rules": st.rules, "rng": rng, "tick": t, "goal_id": g["id"],
               "temperature": round(0.35 - 0.25 * aff["arousal"], 6), "reader": sb.read}
        plan = Planner.plan(g["kind"], public, ctx)
        sig, shape, cost, kind = sig_exact(plan), sig_shape(plan), plan_cost(plan), g["kind"]
        self.cur = {"goal": g["id"], "kind": kind, "len": len(plan["actions"]), "sig": sig}
        dog.check(st, cost)
        if sig in st.rules["bans"]:   # a banned action sequence is never executed
            log.event(t, "banned_plan", {"goal": g["id"], "sig": sig})
            st.spent = round(st.spent + IDLE_COST, 6)
            GoalGenerator.observe(st, g, progress_of(st, g))
            return {"action": "banned", "sig": None, "shape": None, "gain": 0.0, "kind": kind}
        g["attempts"] += 1
        try:
            trace = Planner.dry_run(plan, sb)           # dry-run trace BEFORE any mutation
            log.event(t, "dry_run", {"goal": g["id"], "trace": trace})
            res = self.exe.run(t, plan, trace, criteria, lambda: dog.check(st))
        except SandboxViolation as e:
            self.exe.rollback(t)
            res = {"ok": False, "reason": str(e), "violation": True}
        ok = res["ok"]
        st.spent = round(st.spent + cost, 6)
        st.drives["energy"] = clamp(st.drives["energy"] - ENERGY_PER_COST * cost)
        surprise = abs((1.0 if ok else 0.0) - st.priors["calib"][kind])   # forecast error of this attempt
        st.drives["prediction_error"] = clamp((1 - SURPRISE_EMA) * st.drives["prediction_error"] + SURPRISE_EMA * surprise)
        gain = effect_practice(st, plan, ok) if kind == "practice" else 0.0
        if ok:
            st.authored.extend(a["path"] for a in plan["actions"] if a["path"] not in st.authored)
            if kind == "explore":
                gain = effect_explore(st, public, sb)
            elif kind == "respond":
                st.semantic["answered"].append(g["key"])
                st.drives["contact"], gain = clamp(st.drives["contact"] + CONTACT_GAIN), 1.0
        else:
            cause, change = derive_spec_change(kind, plan, res["reason"], res.get("violation", False))
            entry = self.ledger.append(t, g["id"], kind, cause, change)
            apply_spec_change(st, change)
            log.event(t, "failure_ledger", {"entry": entry["id"], "cause": cause, "spec_change": change})
        pri = st.priors
        pri["lp"][kind] = round(clamp(0.7 * pri["lp"][kind] + 0.3 * gain, 0.02, 1.0), 6)
        pri["cost"][kind] = round(0.8 * pri["cost"][kind] + 0.2 * cost, 6)
        st.episodic.append({"tick": t, "kind": kind, "goal": g["id"], "ok": bool(ok), "cost": cost, "gain": round(gain, 6)})
        verdict = GoalGenerator.observe(st, g, progress_of(st, g))
        log.event(t, "result", {"goal": g["id"], "kind": kind, "ok": ok, "reason": res["reason"],
                                "gain": round(gain, 6), "verdict": verdict})
        return {"action": "exec", "sig": sig, "shape": shape, "gain": gain, "kind": kind, "ok": ok}

    def _handle_trip(self, trip):
        st, t = self.state, self.state.tick
        self.log.event(t, "watchdog_trip", {"code": trip.code, "detail": trip.detail})
        if trip.code != "hard_kill":   # operator kills are logged, not treated as organism defects
            kind = self.cur.get("kind") or "practice"
            change = trip.change or {"type": "raise_cost_estimate", "kind": kind, "factor": 1.25}
            self.ledger.append(t, self.cur.get("goal", "-"), self.cur.get("kind") or "watchdog",
                               f"watchdog {trip.code}: {trip.detail}", change)
            apply_spec_change(st, change)
        self.ckpt.save(st, self.rng, "halt")
        atomic_write(self.halt_path, json.dumps({"tick": t, "code": trip.code, "detail": trip.detail}, sort_keys=True).encode(),
                     os.path.join(self.sb.root, ".meta", "tmp"))
        self.halted = trip.code

    def run(self, max_ticks):
        if os.path.exists(self.halt_path):
            self.halted = "halted_marker"
            return self.halted
        for _ in range(max_ticks):
            try:
                self.tick()
            except WatchdogTrip as trip:
                self._handle_trip(trip)
                return trip.code
            except Exception as e:   # state/files were already restored by tick(); record and re-raise
                self.log.event(self.state.tick, "crash", {"type": type(e).__name__, "msg": str(e)})
                raise
        return "completed"

# ================================= 12. WATCHDOG ===============================
class WatchdogTrip(Exception):
    def __init__(self, code, detail, change=None):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail, self.change = code, detail, change

def check_invariants(st):
    out, last = [], (st.watch["sigs"][-1] if st.watch["sigs"] else None)
    fallback = ({"type": "ban_signature", "sig": last} if last
                else {"type": "raise_cost_estimate", "kind": "practice", "factor": 1.25})
    out += [(f"drive {n} out of range: {st.drives[n]!r}", fallback) for n in DRIVES if not (0.0 <= st.drives[n] <= 1.0)]  # NaN-safe
    out += [(f"lp prior {k} out of range: {v!r}", fallback) for k, v in st.priors["lp"].items() if not (0.0 < v <= 1.0)]
    if len(st.episodic) > EPISODIC_CAP or len(st.queue) > QUEUE_K or not (0.0 <= st.skill <= 1.0):
        out.append(("memory/queue/skill bound violated", fallback))
    return out

class Watchdog:
    def __init__(self, sb, budget_cap=BUDGET_CAP, tick_timeout=TICK_TIMEOUT_S, clock=time.monotonic, use_alarm=False):
        self.sb, self.budget_cap, self.tick_timeout, self.clock, self.use_alarm = sb, budget_cap, tick_timeout, clock, use_alarm
        self.t0 = clock()
    def begin_tick(self):
        self.t0 = self.clock()
    def check(self, st, projected=0.0):
        """Cooperative guard: called between phases and between actions."""
        if os.path.exists(os.path.join(self.sb.root, ".meta", "KILL")):
            raise WatchdogTrip("hard_kill", "KILL file present")
        if st.spent + projected > self.budget_cap:
            raise WatchdogTrip("budget", f"spent {st.spent:.2f} + projected {projected:.2f} exceeds cap {self.budget_cap:.2f}")
        if self.clock() - self.t0 > self.tick_timeout:
            raise WatchdogTrip("timeout", f"tick exceeded {self.tick_timeout}s")
    def arm(self):
        """Preemptive per-tick timeout via SIGALRM where available (main thread, POSIX)."""
        if not self.use_alarm:
            return

        def _h(signum, frame):
            raise WatchdogTrip("timeout", f"SIGALRM after {self.tick_timeout}s")
        try:
            signal.signal(signal.SIGALRM, _h)
            signal.setitimer(signal.ITIMER_REAL, self.tick_timeout)
        except (AttributeError, ValueError):
            self.use_alarm = False
    def disarm(self):
        if self.use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
    def after_tick(self, st, info):
        """Repeated-action detector and drift monitor. Runs after the tick is committed."""
        w = st.watch
        if info.get("sig"):
            w["sigs"] = (w["sigs"] + [info["sig"]])[-REPEAT_R:]
            w["shapes"] = (w["shapes"] + [info["shape"]])[-REPEAT_NOPROGRESS:]
            w["noprog"] = 0 if info["gain"] > PROGRESS_EPS else w["noprog"] + 1
            if len(w["sigs"]) == REPEAT_R and len(set(w["sigs"])) == 1:
                raise WatchdogTrip("repeated_action", f"{REPEAT_R} identical action sequences in a row",
                                   {"type": "ban_signature", "sig": info["sig"]})
            if w["noprog"] >= REPEAT_NOPROGRESS and len(w["shapes"]) == REPEAT_NOPROGRESS and len(set(w["shapes"])) == 1:
                raise WatchdogTrip("repeated_action", f"{REPEAT_NOPROGRESS} same-shape actions with no gain",
                                   {"type": "suppress_kind", "kind": info["kind"], "until": st.tick + 4 * SUPPRESS_TICKS})
        bad = check_invariants(st)
        for kind, name in KIND_DRIVE.items():
            sat = st.drives[name] <= 0.001 if name in LOWER_IS_BETTER else st.drives[name] >= 0.999
            w["pin"][name] = w["pin"].get(name, 0) + 1 if sat else 0
            if w["pin"][name] >= PIN_WINDOW:
                bad.append((f"drive {name} pinned at satisfied extreme for {PIN_WINDOW} ticks (wireheading?)",
                            {"type": "suppress_kind", "kind": kind, "until": st.tick + 4 * SUPPRESS_TICKS}))
        if bad:
            raise WatchdogTrip("drift", bad[0][0], bad[0][1])

# ==================================== 13. MAIN ================================
def main(argv=None):
    ap = argparse.ArgumentParser(description="Persistent artificial organism v0 (delete <root>/.meta/HALT to resume after a trip)")
    ap.add_argument("--root", default="./organism_sandbox", help="sandbox directory (the only place it can touch)")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT, help="ignored when resuming from a checkpoint")
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--budget", type=float, default=BUDGET_CAP)
    ap.add_argument("--demo-world", action="store_true", help="simulate an external environment (seeded)")
    a = ap.parse_args(argv)
    org = Organism(a.root, a.seed, DemoWorld() if a.demo_world else None, budget_cap=a.budget, use_alarm=True)
    result = org.run(a.ticks)
    st = org.state
    print(json.dumps({"result": result, "tick": st.tick, "level": st.level, "skill": st.skill, "spent": st.spent,
                      "drives": {k: round(v, 3) for k, v in st.drives.items()}, "ledger": len(org.ledger.entries())}))
    return 0 if result == "completed" else 3

if __name__ == "__main__":
    sys.exit(main())
