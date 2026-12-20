"""Multi-store memory substrates: sensory ring buffer, chunked working memory, procedural memory, and hash-chained autobiographical timeline."""

from dataclasses import dataclass
import hashlib
import json
import math


DEFAULT_MODALITY_TAU = {
    "iconic": 2.0,
    "echoic": 8.0,
    "tactile": 5.0,
    "symbolic": 10.0,
    "multimodal": 6.0,
}

GENESIS_HASH = "0" * 64


def _chk_finite(val, name="value", lo=None, hi=None):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if lo is not None and fval < lo:
        raise ValueError(f"{name} must be >= {lo}, got {fval}")
    if hi is not None and fval > hi:
        raise ValueError(f"{name} must be <= {hi}, got {fval}")
    return fval


def _chk_tick(val, name="tick"):
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")
    return int(val)


def _chk_non_empty_str(val, name="value"):
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return val.strip()


def _chk_vec(vec, name="vector"):
    if vec is None:
        return None
    if not isinstance(vec, (list, tuple)):
        raise ValueError(f"{name} must be a sequence of floats")
    out = []
    for i, x in enumerate(vec):
        out.append(_chk_finite(x, f"{name}[{i}]"))
    return out


def _chk_json_clone(obj, name="payload"):
    try:
        dumped = json.dumps(obj, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite JSON-serializable: {exc}") from exc
    return json.loads(dumped)


def _canon_hash(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _record_digest(record):
    """Canonical SHA-256 digest covering content, provenance, protection flags, and cue vector."""
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    vec = record.get("vsa_vector")
    if vec is None:
        norm_vec = None
    elif isinstance(vec, (list, tuple)) and all(
        not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
        for x in vec
    ):
        norm_vec = [round(float(x), 9) for x in vec]
    else:
        norm_vec = [round(float(x), 9) for x in _chk_vec(vec, "vsa_vector")]
    conf = record.get("confidence", 0.5)
    conf_r = round(_chk_finite(conf, "confidence", lo=0.0, hi=1.0), 9)
    core = {
        "id": str(record.get("id", "")),
        "tick": int(record.get("tick", 0)),
        "kind": str(record.get("kind", "")),
        "text": str(record.get("text", record.get("statement", ""))),
        "source": str(record.get("source", "")),
        "body": record.get("body", {}),
        "confidence": conf_r,
        "milestone": bool(record.get("milestone", False)),
        "pinned": bool(record.get("pinned", False)),
        "retracted": bool(record.get("retracted", False)),
        "causal_refs": [str(x) for x in (record.get("causal_refs") or [])],
        "corroborating_sources": [str(x) for x in (record.get("corroborating_sources") or [])],
        "vsa_vector": norm_vec,
    }
    return _canon_hash(core)


@dataclass
class SensoryItem:
    """Single modality-tagged sensory buffer trace with finite persistence."""

    item_id: str
    modality: str
    payload: dict
    salience: float
    created_tick: int
    expires_tick: int
    vsa_vector: list | None = None

    def to_dict(self):
        return {
            "item_id": self.item_id,
            "modality": self.modality,
            "payload": _chk_json_clone(self.payload, "payload"),
            "salience": self.salience,
            "created_tick": self.created_tick,
            "expires_tick": self.expires_tick,
            "vsa_vector": list(self.vsa_vector) if self.vsa_vector is not None else None,
        }


class SensoryMemory:
    """Capacity-bounded pre-attentive buffer with modality-differentiated exponential decay."""

    def __init__(self, capacity=32, modality_tau=None):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be an integer >= 1")
        self.capacity = int(capacity)
        taus = dict(DEFAULT_MODALITY_TAU)
        if modality_tau is not None:
            if not isinstance(modality_tau, dict):
                raise ValueError("modality_tau must be a dict")
            for k, v in modality_tau.items():
                taus[_chk_non_empty_str(k, "modality")] = _chk_finite(v, f"tau[{k}]", lo=0.1, hi=1e6)
        self.modality_tau = taus
        self._items = []
        self._seq = 0

    def _tau(self, modality):
        return self.modality_tau.get(modality, 5.0)

    def _activation(self, item, current_tick):
        dt = max(0, current_tick - item.created_tick)
        if current_tick > item.expires_tick:
            return 0.0
        return item.salience * math.exp(-float(dt) / self._tau(item.modality))

    def observe(self, modality, payload, tick, salience=1.0, vsa_vector=None):
        mod = _chk_non_empty_str(modality, "modality")
        t = _chk_tick(tick, "tick")
        sal = _chk_finite(salience, "salience", lo=0.0, hi=1.0)
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dict")
        clean_payload = _chk_json_clone(payload, "payload")
        vec = _chk_vec(vsa_vector, "vsa_vector")
        self._prune_expired(t)
        self._seq += 1
        tau = self._tau(mod)
        ttl = max(1, int(math.ceil(tau * math.log(50.0))))
        item = SensoryItem(
            item_id=f"sens-{self._seq}",
            modality=mod,
            payload=clean_payload,
            salience=sal,
            created_tick=t,
            expires_tick=t + ttl,
            vsa_vector=vec,
        )
        self._items.append(item)
        while len(self._items) > self.capacity:
            self._items.pop(0)
        return item.to_dict()

    def _prune_expired(self, current_tick):
        kept = []
        for it in self._items:
            if current_tick <= it.expires_tick and self._activation(it, current_tick) >= 0.02:
                kept.append(it)
        self._items = kept

    def active(self, current_tick, modality=None):
        t = _chk_tick(current_tick, "current_tick")
        self._prune_expired(t)
        out = []
        for it in self._items:
            if modality is not None and it.modality != modality:
                continue
            act = self._activation(it, t)
            if act >= 0.02:
                rec = it.to_dict()
                rec["activation"] = act
                out.append(rec)
        out.sort(key=lambda r: (-r["activation"], -r["created_tick"], r["item_id"]))
        return out

    def attend(self, current_tick, threshold=0.25, limit=4):
        thr = _chk_finite(threshold, "threshold", lo=0.0, hi=1.0)
        lim = _chk_tick(limit, "limit")
        if lim == 0:
            return []
        return [r for r in self.active(current_tick) if r["activation"] >= thr][:lim]

    def export_state(self):
        return {
            "capacity": self.capacity,
            "modality_tau": dict(self.modality_tau),
            "seq": self._seq,
            "items": [it.to_dict() for it in self._items],
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("SensoryMemory state must be a dict")
        cap = data.get("capacity", 32)
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError("Invalid SensoryMemory capacity")
        taus = data.get("modality_tau", DEFAULT_MODALITY_TAU)
        if not isinstance(taus, dict):
            raise ValueError("Invalid modality_tau")
        clean_taus = {_chk_non_empty_str(k): _chk_finite(v, lo=0.1, hi=1e6) for k, v in taus.items()}
        seq = _chk_tick(data.get("seq", 0), "seq")
        items = data.get("items", [])
        if not isinstance(items, list):
            raise ValueError("Invalid sensory items list")
        loaded = []
        for raw in items[-cap:]:
            if not isinstance(raw, dict):
                raise ValueError("Sensory item must be a dict")
            for req in ("item_id", "modality", "payload", "salience", "created_tick", "expires_tick"):
                if req not in raw:
                    raise ValueError(f"Missing sensory field {req}")
            if not isinstance(raw["payload"], dict):
                raise ValueError("Sensory payload must be a dict")
            loaded.append(
                SensoryItem(
                    item_id=_chk_non_empty_str(raw["item_id"], "item_id"),
                    modality=_chk_non_empty_str(raw["modality"], "modality"),
                    payload=_chk_json_clone(raw["payload"], "payload"),
                    salience=_chk_finite(raw["salience"], "salience", lo=0.0, hi=1.0),
                    created_tick=_chk_tick(raw["created_tick"], "created_tick"),
                    expires_tick=_chk_tick(raw["expires_tick"], "expires_tick"),
                    vsa_vector=_chk_vec(raw.get("vsa_vector"), "vsa_vector"),
                )
            )
        self.capacity = cap
        self.modality_tau = clean_taus
        self._seq = seq
        self._items = loaded


@dataclass
class WorkingSlot:
    """Bounded working-memory chunk slot supporting attentional refresh and bindings."""

    slot_id: str
    chunk_key: str
    content: dict
    activation: float
    goal_relevance: float
    bound_ids: list
    last_refresh_tick: int
    vsa_vector: list | None = None

    def to_dict(self):
        return {
            "slot_id": self.slot_id,
            "chunk_key": self.chunk_key,
            "content": _chk_json_clone(self.content, "content"),
            "activation": self.activation,
            "goal_relevance": self.goal_relevance,
            "bound_ids": list(self.bound_ids),
            "last_refresh_tick": self.last_refresh_tick,
            "vsa_vector": list(self.vsa_vector) if self.vsa_vector is not None else None,
        }


class WorkingMemory:
    """Cowan/Baddeley slot-bounded workspace with chunk consolidation and salience-priority eviction."""

    def __init__(self, capacity=5, refresh_decay=0.12):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 12:
            raise ValueError("WorkingMemory capacity must be int in [1, 12]")
        self.capacity = int(capacity)
        self.refresh_decay = _chk_finite(refresh_decay, "refresh_decay", lo=0.0, hi=2.0)
        self._slots = {}
        self._seq = 0

    def _priority(self, slot, current_tick):
        dt = max(0, current_tick - slot.last_refresh_tick)
        act = slot.activation * math.exp(-self.refresh_decay * float(dt))
        return act * (0.4 + 0.6 * slot.goal_relevance), act

    def bind(self, chunk_key, content, tick, goal_relevance=0.5, bound_ids=None, vsa_vector=None):
        ck = _chk_non_empty_str(chunk_key, "chunk_key")
        t = _chk_tick(tick, "tick")
        rel = _chk_finite(goal_relevance, "goal_relevance", lo=0.0, hi=1.0)
        if not isinstance(content, dict):
            raise ValueError("content must be a dict")
        clean_content = _chk_json_clone(content, "content")
        if isinstance(bound_ids, str):
            raise ValueError("bound_ids must be a sequence, not str")
        bids = list(dict.fromkeys(str(x) for x in (bound_ids or []) if str(x)))
        vec = _chk_vec(vsa_vector, "vsa_vector")

        if ck in self._slots:
            existing = self._slots[ck]
            merged_bids = list(dict.fromkeys(existing.bound_ids + bids))
            merged_content = dict(existing.content)
            merged_content.update(clean_content)
            _, cur_act = self._priority(existing, t)
            existing.content = merged_content
            existing.bound_ids = merged_bids
            existing.activation = min(1.0, max(cur_act, 0.5) + 0.35)
            existing.goal_relevance = max(existing.goal_relevance, rel)
            existing.last_refresh_tick = t
            if vec is not None:
                existing.vsa_vector = vec
            return existing.to_dict(), None

        evicted = None
        if len(self._slots) >= self.capacity:
            victim_key = min(
                self._slots.keys(),
                key=lambda k: (self._priority(self._slots[k], t)[0], self._slots[k].last_refresh_tick, k),
            )
            evicted = self._slots.pop(victim_key).to_dict()

        self._seq += 1
        slot = WorkingSlot(
            slot_id=f"wm-{self._seq}",
            chunk_key=ck,
            content=clean_content,
            activation=1.0,
            goal_relevance=rel,
            bound_ids=bids,
            last_refresh_tick=t,
            vsa_vector=vec,
        )
        self._slots[ck] = slot
        return slot.to_dict(), evicted

    def refresh(self, chunk_key, tick, boost=0.35):
        ck = _chk_non_empty_str(chunk_key, "chunk_key")
        t = _chk_tick(tick, "tick")
        b = _chk_finite(boost, "boost", lo=0.0, hi=1.0)
        slot = self._slots.get(ck)
        if slot is None:
            return None
        _, cur_act = self._priority(slot, t)
        slot.activation = min(1.0, cur_act + b)
        slot.last_refresh_tick = t
        return slot.to_dict()

    def get(self, chunk_key, current_tick=None):
        slot = self._slots.get(chunk_key)
        if slot is None:
            return None
        rec = slot.to_dict()
        if current_tick is not None:
            t = _chk_tick(current_tick, "current_tick")
            prio, eff = self._priority(slot, t)
            rec["effective_activation"] = eff
            rec["priority"] = prio
        return rec

    def decay_step(self, current_tick, prune_below=0.05):
        t = _chk_tick(current_tick, "current_tick")
        floor = _chk_finite(prune_below, "prune_below", lo=0.0, hi=1.0)
        removed = []
        for k in list(self._slots.keys()):
            slot = self._slots[k]
            _, eff = self._priority(slot, t)
            if eff < floor:
                removed.append(self._slots.pop(k).to_dict())
        return removed

    def snapshot(self, current_tick):
        t = _chk_tick(current_tick, "current_tick")
        out = []
        for slot in self._slots.values():
            prio, eff = self._priority(slot, t)
            rec = slot.to_dict()
            rec["effective_activation"] = eff
            rec["priority"] = prio
            out.append(rec)
        out.sort(key=lambda r: (-r["priority"], -r["last_refresh_tick"], r["chunk_key"]))
        return out

    def export_state(self):
        return {
            "capacity": self.capacity,
            "refresh_decay": self.refresh_decay,
            "seq": self._seq,
            "slots": [s.to_dict() for s in self._slots.values()],
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("WorkingMemory state must be a dict")
        cap = data.get("capacity", 5)
        if isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= 12:
            raise ValueError("Invalid WorkingMemory capacity")
        decay = _chk_finite(data.get("refresh_decay", 0.12), "refresh_decay", lo=0.0, hi=2.0)
        seq = _chk_tick(data.get("seq", 0), "seq")
        raw_slots = data.get("slots", [])
        if not isinstance(raw_slots, list):
            raise ValueError("Invalid slots list")
        loaded = {}
        for raw in raw_slots[:cap]:
            if not isinstance(raw, dict):
                raise ValueError("Working slot must be a dict")
            for req in ("slot_id", "chunk_key", "content", "activation", "goal_relevance", "last_refresh_tick"):
                if req not in raw:
                    raise ValueError(f"Missing working slot field {req}")
            if not isinstance(raw["content"], dict):
                raise ValueError("Working slot content must be a dict")
            ck = _chk_non_empty_str(raw["chunk_key"], "chunk_key")
            loaded[ck] = WorkingSlot(
                slot_id=_chk_non_empty_str(raw["slot_id"], "slot_id"),
                chunk_key=ck,
                content=_chk_json_clone(raw["content"], "content"),
                activation=_chk_finite(raw["activation"], "activation", lo=0.0, hi=1.0),
                goal_relevance=_chk_finite(raw["goal_relevance"], "goal_relevance", lo=0.0, hi=1.0),
                bound_ids=[str(x) for x in raw.get("bound_ids", [])],
                last_refresh_tick=_chk_tick(raw["last_refresh_tick"], "last_refresh_tick"),
                vsa_vector=_chk_vec(raw.get("vsa_vector"), "vsa_vector"),
            )
        self.capacity = cap
        self.refresh_decay = decay
        self._seq = seq
        self._slots = loaded


@dataclass
class ProceduralEntry:
    """Skill entry with Beta success statistics, step efficiency EMA, and guarded automaticity."""

    skill_id: str
    name: str
    preconditions: list
    steps: list
    effects: list
    alpha: float
    beta: float
    executions: int
    successes: int
    steps_ema: float
    automaticity: float
    streak: int
    last_tick: int
    sha256: str

    def to_dict(self):
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "preconditions": list(self.preconditions),
            "steps": list(self.steps),
            "effects": list(self.effects),
            "alpha": self.alpha,
            "beta": self.beta,
            "executions": self.executions,
            "successes": self.successes,
            "steps_ema": self.steps_ema,
            "automaticity": self.automaticity,
            "streak": self.streak,
            "last_tick": self.last_tick,
            "sha256": self.sha256,
        }


class ProceduralMemory:
    """Compiled skill store supporting automaticity growth on success and fault de-automatization."""

    def __init__(self, auto_k=0.35):
        self.auto_k = _chk_finite(auto_k, "auto_k", lo=0.01, hi=5.0)
        self._skills = {}
        self._seq = 0

    def _seal(self, entry):
        return _canon_hash({
            "skill_id": entry.skill_id,
            "name": entry.name,
            "preconditions": entry.preconditions,
            "steps": entry.steps,
            "effects": entry.effects,
            "alpha": round(entry.alpha, 9),
            "beta": round(entry.beta, 9),
            "executions": entry.executions,
            "successes": entry.successes,
            "steps_ema": round(entry.steps_ema, 9),
            "automaticity": round(entry.automaticity, 9),
            "streak": entry.streak,
            "last_tick": entry.last_tick,
        })

    def register(self, name, preconditions, steps, effects, tick=0, skill_id=None):
        nm = _chk_non_empty_str(name, "name")
        t = _chk_tick(tick, "tick")
        if isinstance(preconditions, str) or isinstance(steps, str) or isinstance(effects, str):
            raise ValueError("preconditions, steps, and effects must be sequences, not strings")
        pre = [str(x).lower() for x in preconditions]
        st = [str(x) for x in steps if str(x)]
        eff = [str(x).lower() for x in effects]
        if not st:
            raise ValueError("Procedural steps cannot be empty")
        if skill_id is None:
            self._seq += 1
            sid = f"proc-{self._seq}"
        else:
            sid = _chk_non_empty_str(skill_id, "skill_id")
        entry = ProceduralEntry(
            skill_id=sid,
            name=nm,
            preconditions=pre,
            steps=st,
            effects=eff,
            alpha=1.0,
            beta=1.0,
            executions=0,
            successes=0,
            steps_ema=float(len(st)),
            automaticity=0.0,
            streak=0,
            last_tick=t,
            sha256="",
        )
        entry.sha256 = self._seal(entry)
        self._skills[sid] = entry
        return entry.to_dict()

    def record_outcome(self, skill_id, success, steps_taken, tick):
        sid = _chk_non_empty_str(skill_id, "skill_id")
        if sid not in self._skills:
            raise KeyError(f"Unknown skill_id: {sid}")
        if not isinstance(success, bool):
            raise ValueError("success must be a bool")
        taken = _chk_finite(steps_taken, "steps_taken", lo=0.0, hi=1e6)
        t = _chk_tick(tick, "tick")
        e = self._skills[sid]
        e.executions += 1
        e.last_tick = t
        if e.executions == 1:
            e.steps_ema = taken
        else:
            e.steps_ema = 0.7 * e.steps_ema + 0.3 * taken
        if success:
            e.successes += 1
            e.alpha += 1.0
            e.streak += 1
            e.automaticity = 1.0 - math.exp(-self.auto_k * float(e.streak))
        else:
            e.beta += 1.0
            e.streak = 0
            e.automaticity *= 0.45
        e.sha256 = self._seal(e)
        return e.to_dict()

    def match(self, context_tokens, min_success_prob=0.3, top_k=5):
        thr = _chk_finite(min_success_prob, "min_success_prob", lo=0.0, hi=1.0)
        lim = _chk_tick(top_k, "top_k")
        ctx = {str(x).lower() for x in context_tokens}
        ranked = []
        for e in self._skills.values():
            pre_set = set(e.preconditions)
            cov = 1.0 if not pre_set else float(len(pre_set & ctx)) / float(len(pre_set))
            if pre_set and cov <= 0.0:
                continue
            prob = e.alpha / (e.alpha + e.beta)
            if prob < thr:
                continue
            score = cov * prob * (1.0 + 0.25 * e.automaticity)
            rec = e.to_dict()
            rec["success_prob"] = prob
            rec["coverage"] = cov
            rec["score"] = score
            ranked.append((-score, e.skill_id, rec))
        ranked.sort()
        return [r[2] for r in ranked[:lim]]

    def get(self, skill_id):
        e = self._skills.get(skill_id)
        return e.to_dict() if e is not None else None

    def export_state(self):
        return {
            "auto_k": self.auto_k,
            "seq": self._seq,
            "skills": [e.to_dict() for e in self._skills.values()],
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("ProceduralMemory state must be a dict")
        auto_k = _chk_finite(data.get("auto_k", 0.35), "auto_k", lo=0.01, hi=5.0)
        seq = _chk_tick(data.get("seq", 0), "seq")
        raw_skills = data.get("skills", [])
        if not isinstance(raw_skills, list):
            raise ValueError("Invalid procedural skills list")
        loaded = {}
        for raw in raw_skills:
            if not isinstance(raw, dict):
                raise ValueError("Skill must be a dict")
            for req in ("skill_id", "name", "alpha", "beta", "executions", "successes", "steps_ema", "automaticity", "last_tick", "sha256"):
                if req not in raw:
                    raise ValueError(f"Missing procedural field {req}")
            steps_raw = raw.get("steps", [])
            if not isinstance(steps_raw, list) or not steps_raw:
                raise ValueError("Procedural steps cannot be empty")
            sid = _chk_non_empty_str(raw["skill_id"], "skill_id")
            entry = ProceduralEntry(
                skill_id=sid,
                name=_chk_non_empty_str(raw["name"], "name"),
                preconditions=[str(x).lower() for x in raw.get("preconditions", [])],
                steps=[str(x) for x in steps_raw if str(x)],
                effects=[str(x).lower() for x in raw.get("effects", [])],
                alpha=_chk_finite(raw["alpha"], "alpha", lo=0.01),
                beta=_chk_finite(raw["beta"], "beta", lo=0.01),
                executions=_chk_tick(raw["executions"], "executions"),
                successes=_chk_tick(raw["successes"], "successes"),
                steps_ema=_chk_finite(raw["steps_ema"], "steps_ema", lo=0.0),
                automaticity=_chk_finite(raw["automaticity"], "automaticity", lo=0.0, hi=1.0),
                streak=_chk_tick(raw.get("streak", 0), "streak"),
                last_tick=_chk_tick(raw["last_tick"], "last_tick"),
                sha256=_chk_non_empty_str(raw["sha256"], "sha256"),
            )
            if not entry.steps or entry.successes > entry.executions:
                raise ValueError(f"Invalid procedural statistics for {sid}")
            if entry.sha256 != self._seal(entry):
                raise ValueError(f"Corrupt checksum for procedure {sid}")
            loaded[sid] = entry
        self.auto_k = auto_k
        self._seq = seq
        self._skills = loaded


@dataclass
class AutobiographicalEntry:
    """Hash-chained autobiographical timeline entry with epoch & milestone tagging."""

    entry_id: str
    tick: int
    epoch: str
    kind: str
    summary: str
    themes: list
    causal_refs: list
    milestone: bool
    importance: float
    prev_hash: str
    sha256: str

    def to_dict(self):
        return {
            "entry_id": self.entry_id,
            "tick": self.tick,
            "epoch": self.epoch,
            "kind": self.kind,
            "summary": self.summary,
            "themes": list(self.themes),
            "causal_refs": list(self.causal_refs),
            "milestone": self.milestone,
            "importance": self.importance,
            "prev_hash": self.prev_hash,
            "sha256": self.sha256,
        }


class AutobiographicalMemory:
    """Monotonic, hash-chained longitudinal self-history supporting epoch/milestone queries."""

    def __init__(self, recent_limit=32):
        if isinstance(recent_limit, bool) or not isinstance(recent_limit, int) or recent_limit < 1:
            raise ValueError("recent_limit must be an int >= 1")
        self.recent_limit = int(recent_limit)
        self._entries = []
        self._seq = 0

    def _entry_hash(self, entry):
        return _canon_hash({
            "entry_id": entry.entry_id,
            "tick": entry.tick,
            "epoch": entry.epoch,
            "kind": entry.kind,
            "summary": entry.summary,
            "themes": entry.themes,
            "causal_refs": entry.causal_refs,
            "milestone": entry.milestone,
            "importance": round(entry.importance, 9),
            "prev_hash": entry.prev_hash,
        })

    def record(self, tick, kind, summary, epoch="default", themes=None, causal_refs=None, milestone=False, importance=0.5):
        t = _chk_tick(tick, "tick")
        if self._entries and t < self._entries[-1].tick:
            raise ValueError(f"Autobiographical tick {t} precedes previous tick {self._entries[-1].tick}")
        knd = _chk_non_empty_str(kind, "kind")
        summ = _chk_non_empty_str(summary, "summary")
        ep = _chk_non_empty_str(epoch, "epoch")
        imp = _chk_finite(importance, "importance", lo=0.0, hi=1.0)
        if not isinstance(milestone, bool):
            raise ValueError("milestone must be bool")
        self._seq += 1
        existing_ids = {e.entry_id for e in self._entries}
        while f"auto-{self._seq}" in existing_ids:
            self._seq += 1
        prev = self._entries[-1].sha256 if self._entries else GENESIS_HASH
        entry = AutobiographicalEntry(
            entry_id=f"auto-{self._seq}",
            tick=t,
            epoch=ep,
            kind=knd,
            summary=summ,
            themes=sorted({str(x).lower() for x in (themes or []) if str(x)}),
            causal_refs=[str(x) for x in (causal_refs or []) if str(x)],
            milestone=milestone,
            importance=imp,
            prev_hash=prev,
            sha256="",
        )
        entry.sha256 = self._entry_hash(entry)
        self._entries.append(entry)
        return entry.to_dict()

    def by_epoch(self, epoch):
        return [e.to_dict() for e in self._entries if e.epoch == epoch]

    def milestones(self):
        return [e.to_dict() for e in self._entries if e.milestone]

    def timeline(self, t0=None, t1=None):
        lo = _chk_tick(t0, "t0") if t0 is not None else None
        hi = _chk_tick(t1, "t1") if t1 is not None else None
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("t0 must be <= t1")
        out = []
        for e in self._entries:
            if lo is not None and e.tick < lo:
                continue
            if hi is not None and e.tick > hi:
                continue
            out.append(e.to_dict())
        return out

    def recent(self, limit=None):
        lim = self.recent_limit if limit is None else _chk_tick(limit, "limit")
        if lim == 0:
            return []
        return [e.to_dict() for e in self._entries[-lim:]]

    def verify_chain(self):
        prev = GENESIS_HASH
        last_tick = -1
        seen_ids = set()
        for idx, e in enumerate(self._entries):
            if e.entry_id in seen_ids:
                return {"valid": False, "broken_index": idx, "reason": "duplicate_entry_id"}
            seen_ids.add(e.entry_id)
            if e.tick < last_tick:
                return {"valid": False, "broken_index": idx, "reason": "non_monotonic_tick"}
            if e.prev_hash != prev:
                return {"valid": False, "broken_index": idx, "reason": "prev_hash_mismatch"}
            if self._entry_hash(e) != e.sha256:
                return {"valid": False, "broken_index": idx, "reason": "sha256_mismatch"}
            prev = e.sha256
            last_tick = e.tick
        return {"valid": True, "length": len(self._entries), "head_hash": prev}

    def export_state(self):
        return {
            "recent_limit": self.recent_limit,
            "seq": self._seq,
            "entries": [e.to_dict() for e in self._entries],
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("AutobiographicalMemory state must be a dict")
        lim = data.get("recent_limit", 32)
        if isinstance(lim, bool) or not isinstance(lim, int) or lim < 1:
            raise ValueError("Invalid recent_limit")
        seq = _chk_tick(data.get("seq", 0), "seq")
        raw_entries = data.get("entries", [])
        if not isinstance(raw_entries, list):
            raise ValueError("Invalid autobiographical entries list")
        loaded = []
        seen_ids = set()
        max_suffix = seq
        for raw in raw_entries:
            if not isinstance(raw, dict):
                raise ValueError("Autobiographical entry must be a dict")
            for req in ("entry_id", "tick", "epoch", "kind", "summary", "milestone", "importance", "prev_hash", "sha256"):
                if req not in raw:
                    raise ValueError(f"Missing autobiographical field {req}")
            if not isinstance(raw["milestone"], bool):
                raise ValueError("Autobiographical milestone must be bool")
            eid = _chk_non_empty_str(raw["entry_id"], "entry_id")
            if eid in seen_ids:
                raise ValueError(f"Duplicate autobiographical entry_id: {eid}")
            seen_ids.add(eid)
            if eid.startswith("auto-") and eid[5:].isdigit():
                max_suffix = max(max_suffix, int(eid[5:]))
            loaded.append(
                AutobiographicalEntry(
                    entry_id=eid,
                    tick=_chk_tick(raw["tick"], "tick"),
                    epoch=_chk_non_empty_str(raw["epoch"], "epoch"),
                    kind=_chk_non_empty_str(raw["kind"], "kind"),
                    summary=_chk_non_empty_str(raw["summary"], "summary"),
                    themes=[str(x) for x in raw.get("themes", [])],
                    causal_refs=[str(x) for x in raw.get("causal_refs", [])],
                    milestone=raw["milestone"],
                    importance=_chk_finite(raw["importance"], "importance", lo=0.0, hi=1.0),
                    prev_hash=_chk_non_empty_str(raw["prev_hash"], "prev_hash"),
                    sha256=_chk_non_empty_str(raw["sha256"], "sha256"),
                )
            )
        prev_entries, prev_seq, prev_lim = self._entries, self._seq, self.recent_limit
        try:
            self.recent_limit = lim
            self._seq = max_suffix
            self._entries = loaded
            status = self.verify_chain()
            if not status["valid"]:
                raise ValueError(f"Autobiographical chain corrupt at index {status['broken_index']}: {status['reason']}")
        except Exception:
            self._entries, self._seq, self.recent_limit = prev_entries, prev_seq, prev_lim
            raise
