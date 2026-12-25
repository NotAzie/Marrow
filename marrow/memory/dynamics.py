"""Memory dynamics: ACT-R temporal activation, Hopfield & spreading association, hybrid retrieval, prioritized replay, CLS compression/abstraction, forgetting, and labile reconsolidation."""

import functools
import math
import re

from marrow.core.rng import Rng
from marrow.memory.stores import (
    _canon_hash,
    _chk_finite,
    _chk_non_empty_str,
    _chk_tick,
    _chk_vec,
    _record_digest,
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CONTRACTION_RE = re.compile(r"\b([a-z]+)n't\b")
_NEGATION_TOKENS = frozenset({
    "not", "never", "no", "false", "cannot", "cant", "without", "absent",
    "fail", "fails", "failed", "failing", "unable", "denies", "deny", "refuse", "refuses",
})
_STOP_STEMS = frozenset({"the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "has", "have"})


@functools.lru_cache(maxsize=4096)
def _tokenize_stemmed_cached(text):
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if len(tok) <= 1:
            continue
        # Preserve alphanumeric identifiers like `cue77x` or pure numbers intact.
        if any(ch.isdigit() for ch in tok):
            out.append(tok)
            continue
        stem = tok
        if len(stem) > 5 and stem.endswith("ing"):
            stem = stem[:-3]
        elif len(stem) > 4 and stem.endswith("ed"):
            stem = stem[:-2]
        elif len(stem) > 4 and stem.endswith("ly"):
            stem = stem[:-2]
        elif len(stem) > 4 and stem.endswith("es") and not stem.endswith("ses"):
            stem = stem[:-2]
        elif len(stem) > 3 and stem.endswith("s") and not stem.endswith("ss"):
            stem = stem[:-1]
        out.append(stem)
    return tuple(out)


def tokenize_stemmed(text):
    """Deterministically tokenize and lightly stem lowercase alphanumeric terms."""
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    return list(_tokenize_stemmed_cached(text))


def base_level_activation(access_ticks, current_tick, decay=0.5):
    """ACT-R rational base-level activation ln(sum_j max(1, t - t_j)^(-decay))."""
    t_now = _chk_tick(current_tick, "current_tick")
    d = _chk_finite(decay, "decay", lo=0.01, hi=2.0)
    if not isinstance(access_ticks, (list, tuple)):
        raise ValueError("access_ticks must be a sequence of ticks")
    if not access_ticks:
        return -10.0
    total = 0.0
    for idx, at in enumerate(access_ticks):
        t_acc = _chk_tick(at, f"access_ticks[{idx}]")
        if t_acc > t_now:
            raise ValueError(f"access_ticks[{idx}]={t_acc} exceeds current_tick={t_now}")
        dt = float(max(1, t_now - t_acc))
        total += dt ** (-d)
    return math.log(max(1e-12, total))


def ebbinghaus_retention(elapsed_ticks, stability=10.0, decay=0.5):
    """Stability-scaled power-law retention curve (1 + elapsed / stability)^(-decay)."""
    elapsed = _chk_finite(elapsed_ticks, "elapsed_ticks", lo=0.0)
    stab = _chk_finite(stability, "stability", lo=1e-4)
    d = _chk_finite(decay, "decay", lo=0.01, hi=3.0)
    return (1.0 + elapsed / stab) ** (-d)


def _l2_normalize(vec):
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        raise ValueError("Zero-norm vector cannot be normalized")
    return [x / norm for x in vec]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _negation_polarity(text):
    lowered = str(text).lower().replace("can't", "cannot").replace("won't", "will not").replace("shan't", "shall not")
    lowered = _CONTRACTION_RE.sub(r"\1 not", lowered)
    raw_tokens = _TOKEN_RE.findall(lowered)
    neg_count = sum(1 for tok in raw_tokens if tok in _NEGATION_TOKENS)
    return (neg_count % 2) == 1


class TemporalIndex:
    """Tracks access spacing histories, stability reinforcement, and chronological sequence links."""

    def __init__(self, stability_gain=0.35):
        self.stability_gain = _chk_finite(stability_gain, "stability_gain", lo=0.0, hi=5.0)
        self._records = {}
        self._timeline = []

    def record_access(self, record_id, tick, stability=10.0, spaced=True):
        rid = _chk_non_empty_str(record_id, "record_id")
        t = _chk_tick(tick, "tick")
        stab = _chk_finite(stability, "stability", lo=0.1)
        rec = self._records.get(rid)
        if rec is None:
            rec = {"created_tick": t, "access_ticks": [t], "stability": stab}
            self._records[rid] = rec
            self._timeline.append((t, rid))
            self._timeline.sort(key=lambda pair: (pair[0], pair[1]))
        else:
            last_t = rec["access_ticks"][-1]
            if t < last_t:
                raise ValueError(f"Non-monotonic access tick {t} < {last_t} for {rid}")
            gap = t - last_t
            rec["access_ticks"].append(t)
            # Spacing effect: distributed repetitions (gap >= 2) consolidate stability more than massed ones.
            spacing_mult = 1.0 + min(2.0, math.log1p(float(gap))) if (spaced and gap >= 1) else 0.2
            rec["stability"] *= 1.0 + self.stability_gain * spacing_mult
        return dict(rec, access_ticks=list(rec["access_ticks"]))

    def remove(self, record_id):
        self._records.pop(record_id, None)
        self._timeline = [(t, rid) for t, rid in self._timeline if rid != record_id]

    def activation(self, record_id, current_tick, decay=0.5):
        rec = self._records.get(record_id)
        if rec is None:
            return -10.0
        return base_level_activation(rec["access_ticks"], current_tick, decay=decay)

    def retention(self, record_id, current_tick, decay=0.5):
        t_now = _chk_tick(current_tick, "current_tick")
        rec = self._records.get(record_id)
        if rec is None:
            return 0.0
        elapsed = max(0, t_now - rec["access_ticks"][-1])
        return ebbinghaus_retention(elapsed, stability=rec["stability"], decay=decay)

    def neighbors(self, record_id, window=2):
        w = _chk_tick(window, "window")
        idx = next((i for i, (_, rid) in enumerate(self._timeline) if rid == record_id), None)
        if idx is None:
            return {"before": [], "after": []}
        before = [rid for _, rid in self._timeline[max(0, idx - w) : idx]]
        after = [rid for _, rid in self._timeline[idx + 1 : idx + 1 + w]]
        return {"before": before, "after": after}

    def range_ids(self, t0, t1):
        lo = _chk_tick(t0, "t0")
        hi = _chk_tick(t1, "t1")
        if lo > hi:
            raise ValueError("t0 must be <= t1")
        return [rid for t, rid in self._timeline if lo <= t <= hi]

    def get(self, record_id):
        rec = self._records.get(record_id)
        return dict(rec, access_ticks=list(rec["access_ticks"])) if rec is not None else None

    def export_state(self):
        return {
            "stability_gain": self.stability_gain,
            "records": {k: dict(v, access_ticks=list(v["access_ticks"])) for k, v in self._records.items()},
            "timeline": [[t, rid] for t, rid in self._timeline],
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("TemporalIndex state must be a dict")
        self.stability_gain = _chk_finite(data.get("stability_gain", 0.35), "stability_gain", lo=0.0, hi=5.0)
        recs = data.get("records", {})
        if not isinstance(recs, dict):
            raise ValueError("Invalid TemporalIndex records")
        loaded = {}
        for rid, rec in recs.items():
            if not isinstance(rec, dict):
                raise ValueError("Temporal record must be a dict")
            for req in ("created_tick", "access_ticks", "stability"):
                if req not in rec:
                    raise ValueError(f"Missing TemporalIndex field {req}")
            acc = [_chk_tick(t, "access_tick") for t in rec["access_ticks"]]
            if not acc:
                raise ValueError(f"TemporalIndex access_ticks cannot be empty for {rid}")
            loaded[_chk_non_empty_str(rid)] = {
                "created_tick": _chk_tick(rec["created_tick"], "created_tick"),
                "access_ticks": acc,
                "stability": _chk_finite(rec["stability"], "stability", lo=0.1),
            }
        tl = []
        for pair in data.get("timeline", []):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Invalid timeline tuple")
            tl.append((_chk_tick(pair[0]), _chk_non_empty_str(pair[1])))
        tl.sort(key=lambda p: (p[0], p[1]))
        self._records = loaded
        self._timeline = tl


class AssociativeHopfield:
    """Modern Continuous Hopfield attractor memory over normalized dense/VSA cues."""

    def __init__(self, dim=64, beta=8.0, max_patterns=512):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 4:
            raise ValueError("dim must be int >= 4")
        if isinstance(max_patterns, bool) or not isinstance(max_patterns, int) or max_patterns < 1:
            raise ValueError("max_patterns must be int >= 1")
        self.dim = int(dim)
        self.beta = _chk_finite(beta, "beta", lo=0.1, hi=100.0)
        self.max_patterns = int(max_patterns)
        self._patterns = {}
        self._order = []

    def store(self, item_id, vec):
        iid = _chk_non_empty_str(item_id, "item_id")
        v = _chk_vec(vec, "vec")
        if v is None or len(v) != self.dim:
            raise ValueError(f"Expected vector of dimension {self.dim}")
        normed = _l2_normalize(v)
        if iid not in self._patterns:
            self._order.append(iid)
        self._patterns[iid] = normed
        while len(self._order) > self.max_patterns:
            evicted = self._order.pop(0)
            self._patterns.pop(evicted, None)
        return normed

    def remove(self, item_id):
        self._patterns.pop(item_id, None)
        self._order = [x for x in self._order if x != item_id]

    def complete(self, cue_vec, steps=2, top_k=5):
        v = _chk_vec(cue_vec, "cue_vec")
        if v is None or len(v) != self.dim:
            raise ValueError(f"Expected cue vector of dimension {self.dim}")
        n_steps = _chk_tick(steps, "steps")
        lim = _chk_tick(top_k, "top_k")
        xi = _l2_normalize(v)
        if not self._order:
            return {"vector": xi, "matches": []}
        keys = [self._patterns[iid] for iid in self._order]
        for _ in range(n_steps):
            logits = [self.beta * _dot(k, xi) for k in keys]
            m = max(logits)
            exps = [math.exp(l - m) for l in logits]
            denom = sum(exps)
            weights = [e / denom for e in exps]
            nxt = [0.0] * self.dim
            for w, k in zip(weights, keys):
                if w < 1e-12:
                    continue
                for d_i in range(self.dim):
                    nxt[d_i] += w * k[d_i]
            if math.sqrt(sum(x * x for x in nxt)) > 1e-12:
                xi = _l2_normalize(nxt)
        sims = [(_dot(self._patterns[iid], xi), iid) for iid in self._order]
        sims.sort(key=lambda pair: (-pair[0], pair[1]))
        return {
            "vector": xi,
            "matches": [{"id": iid, "similarity": sim} for sim, iid in sims[:lim]],
        }

    def export_state(self):
        return {
            "dim": self.dim,
            "beta": self.beta,
            "max_patterns": self.max_patterns,
            "order": list(self._order),
            "patterns": {k: list(v) for k, v in self._patterns.items()},
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("AssociativeHopfield state must be a dict")
        dim = data.get("dim", 64)
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 4:
            raise ValueError("Invalid Hopfield dim")
        self.dim = dim
        self.beta = _chk_finite(data.get("beta", 8.0), "beta", lo=0.1, hi=100.0)
        mp = data.get("max_patterns", 512)
        if isinstance(mp, bool) or not isinstance(mp, int) or mp < 1:
            raise ValueError("Invalid max_patterns")
        self.max_patterns = mp
        raw_pats = data.get("patterns", {})
        raw_order = data.get("order", [])
        if not isinstance(raw_pats, dict) or not isinstance(raw_order, list):
            raise ValueError("Invalid Hopfield patterns/order")
        self._patterns = {}
        self._order = []
        for iid in raw_order:
            if iid in raw_pats:
                self.store(iid, raw_pats[iid])


class SpreadingGraph:
    """Weighted associative graph with fan-penalized multi-hop spreading activation."""

    def __init__(self):
        self._adj = {}

    def add_link(self, src, dst, weight=0.5, relation="assoc", bidirectional=True):
        s = _chk_non_empty_str(src, "src")
        d = _chk_non_empty_str(dst, "dst")
        w = _chk_finite(weight, "weight", lo=0.0, hi=5.0)
        rel = _chk_non_empty_str(relation, "relation")
        if s == d:
            return
        self._adj.setdefault(s, {})[d] = {"weight": w, "relation": rel}
        if bidirectional:
            self._adj.setdefault(d, {})[s] = {"weight": w, "relation": rel}

    def prune_nodes(self, valid_ids):
        valid = set(valid_ids)
        removed = 0
        for s in list(self._adj.keys()):
            if s not in valid:
                removed += len(self._adj[s])
                self._adj.pop(s)
                continue
            nbrs = self._adj[s]
            for d in list(nbrs.keys()):
                if d not in valid:
                    nbrs.pop(d)
                    removed += 1
        return removed

    def edges_list(self):
        out = []
        for s, nbrs in self._adj.items():
            for d, meta in nbrs.items():
                out.append({"src": s, "dst": d, "weight": meta["weight"], "relation": meta["relation"]})
        return out

    def spread(self, seeds, depth=2, decay=0.5, fan_penalty=True):
        if not isinstance(seeds, dict):
            raise ValueError("seeds must be {node_id: weight}")
        d_lim = _chk_tick(depth, "depth")
        dec = _chk_finite(decay, "decay", lo=0.05, hi=1.0)
        act = {}
        frontier = {}
        for k, v in seeds.items():
            fv = _chk_finite(v, f"seed[{k}]", lo=0.0)
            if fv > 0.0:
                act[k] = fv
                frontier[k] = fv
        for _ in range(d_lim):
            nxt = {}
            for src, s_act in frontier.items():
                nbrs = self._adj.get(src)
                if not nbrs:
                    continue
                fan = math.sqrt(float(len(nbrs))) if fan_penalty else 1.0
                for dst, meta in nbrs.items():
                    delta = (s_act * meta["weight"] * dec) / fan
                    if delta <= 1e-6:
                        continue
                    nxt[dst] = nxt.get(dst, 0.0) + delta
            if not nxt:
                break
            for k, v in nxt.items():
                act[k] = min(2.0, act.get(k, 0.0) + v)
            frontier = nxt
        return act

    def export_state(self):
        return {
            "adj": {
                s: {d: dict(meta) for d, meta in nbrs.items()}
                for s, nbrs in self._adj.items()
            }
        }

    def load_state(self, data):
        if not isinstance(data, dict) or not isinstance(data.get("adj", {}), dict):
            raise ValueError("SpreadingGraph state must be a dict")
        loaded = {}
        for s, nbrs in data.get("adj", {}).items():
            if not isinstance(nbrs, dict):
                raise ValueError("Invalid adjacency bucket")
            loaded[_chk_non_empty_str(s)] = {
                _chk_non_empty_str(d): {
                    "weight": _chk_finite(meta["weight"], "weight", lo=0.0, hi=5.0),
                    "relation": _chk_non_empty_str(meta["relation"], "relation"),
                }
                for d, meta in nbrs.items()
            }
        self._adj = loaded


class HybridRetriever:
    """Fuses stemmed BM25, Hopfield/VSA cosine, spreading activation, ACT-R recency, confidence, and negation parity."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = _chk_finite(k1, "k1", lo=0.1, hi=5.0)
        self.b = _chk_finite(b, "b", lo=0.0, hi=1.0)

    def score(
        self,
        query_text,
        docs,
        current_tick,
        query_vec=None,
        temporal=None,
        hopfield=None,
        spread_graph=None,
        confidence_fn=None,
        top_k=5,
        exclude_tampered=True,
    ):
        t_now = _chk_tick(current_tick, "current_tick")
        lim = _chk_tick(top_k, "top_k")
        if lim == 0 or not docs:
            return []
        q_stems = tokenize_stemmed(query_text)
        q_neg = _negation_polarity(query_text)
        q_content = [s for s in q_stems if s not in _STOP_STEMS] or q_stems
        q_set = set(q_content)

        doc_tokens = {}
        df = {}
        total_len = 0
        eligible = []
        for doc in docs:
            if exclude_tampered:
                if doc.get("tampered"):
                    continue
                if doc.get("sha256") and doc["sha256"] != _record_digest(doc):
                    continue
            did = doc["id"]
            stems = tokenize_stemmed(doc.get("text", ""))
            doc_tokens[did] = stems
            total_len += len(stems)
            for s in set(stems):
                df[s] = df.get(s, 0) + 1
            eligible.append(doc)
        if not eligible:
            return []

        n_docs = float(len(eligible))
        avg_dl = max(1.0, float(total_len) / n_docs)
        idf = {s: math.log((n_docs - float(c) + 0.5) / (float(c) + 0.5) + 1.0) for s, c in df.items()}

        hop_sims = {}
        if hopfield is not None and query_vec is not None:
            comp = hopfield.complete(query_vec, steps=2, top_k=max(12, lim * 3))
            hop_sims = {m["id"]: max(0.0, m["similarity"]) for m in comp["matches"]}

        # Compute BM25 first to seed spreading activation from top literal lexical anchors.
        bm25_raw = {}
        for doc in eligible:
            did = doc["id"]
            stems = doc_tokens[did]
            dl = float(max(1, len(stems)))
            tf = {}
            for s in stems:
                tf[s] = tf.get(s, 0) + 1
            s_bm = 0.0
            for qs in q_set:
                f = float(tf.get(qs, 0))
                if f <= 0.0:
                    continue
                s_bm += idf.get(qs, 0.0) * (
                    f * (self.k1 + 1.0) / (f + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl)))
                )
            bm25_raw[did] = s_bm

        max_bm25 = max(bm25_raw.values()) if bm25_raw else 0.0
        spread_act = {}
        if spread_graph is not None:
            seeds = {}
            for did, val in sorted(bm25_raw.items(), key=lambda kv: -kv[1])[:3]:
                if val > 0.0:
                    seeds[did] = val / max(1e-6, max_bm25)
            for did, sim in list(hop_sims.items())[:3]:
                if sim > 0.25:
                    seeds[did] = max(seeds.get(did, 0.0), sim)
            if seeds:
                spread_act = spread_graph.spread(seeds, depth=2, decay=0.5, fan_penalty=True)

        ranked = []
        for doc in eligible:
            did = doc["id"]
            bm_norm = bm25_raw[did] / max(1.0, max_bm25) if max_bm25 > 0.0 else 0.0
            dense = hop_sims.get(did, 0.0)
            if dense == 0.0 and query_vec is not None and doc.get("vsa_vector") is not None:
                try:
                    dense = max(0.0, _dot(_l2_normalize(query_vec), _l2_normalize(doc["vsa_vector"])))
                except ValueError:
                    dense = 0.0
            spr = min(1.0, spread_act.get(did, 0.0) * 0.5)
            temp_boost = 0.0
            if temporal is not None and temporal.get(did) is not None:
                act_b = temporal.activation(did, t_now)
                temp_boost = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, act_b))))
            conf_raw = confidence_fn(did) if confidence_fn is not None else doc.get("confidence", 0.5)
            conf = _chk_finite(conf_raw, "confidence", lo=0.0, hi=1.0)
            d_neg = _negation_polarity(doc.get("text", ""))
            # Negation parity penalty triggers when query/doc share content stems cleanly yet invert polarity.
            overlap = len(q_set & set(doc_tokens[did]))
            neg_mismatch = bool(overlap >= 2 and d_neg != q_neg)
            base_score = 0.45 * bm_norm + 0.25 * dense + 0.12 * spr + 0.10 * temp_boost + 0.08 * conf
            if doc.get("retracted"):
                base_score *= 0.2
            if neg_mismatch:
                base_score *= 0.35
            ranked.append((
                -round(base_score, 9),
                -int(doc.get("tick", 0)),
                did,
                {
                    "id": did,
                    "tick": int(doc.get("tick", 0)),
                    "text": doc.get("text", ""),
                    "kind": doc.get("kind", "unknown"),
                    "source": doc.get("source", ""),
                    "confidence": conf,
                    "bm25": round(bm25_raw[did], 6),
                    "dense": round(dense, 6),
                    "spreading": round(spr, 6),
                    "temporal": round(temp_boost, 6),
                    "negation_mismatch": neg_mismatch,
                    "final_score": round(base_score, 6),
                },
            ))
        ranked.sort(key=lambda item: item[:3])
        return [item[3] for item in ranked[:lim]]


class PrioritizedReplayBuffer:
    """Schaul et al. priority-weighted replay buffer with deterministic Rng sampling."""

    def __init__(self, capacity=512, alpha=0.6):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be int >= 1")
        self.capacity = int(capacity)
        self.alpha = _chk_finite(alpha, "alpha", lo=0.0, hi=2.0)
        self._items = {}
        self._order = []

    def push(self, item_id, prediction_error=0.0, salience=0.5, novelty=0.5, tick=0):
        iid = _chk_non_empty_str(item_id, "item_id")
        pe = _chk_finite(prediction_error, "prediction_error", lo=0.0)
        sal = _chk_finite(salience, "salience", lo=0.0, hi=1.0)
        nov = _chk_finite(novelty, "novelty", lo=0.0, hi=1.0)
        t = _chk_tick(tick, "tick")
        capped_pe = min(1e6, pe)
        raw_p = 2.0 * capped_pe + 0.5 * sal + 0.25 * nov + 0.01
        if iid not in self._items:
            self._order.append(iid)
        self._items[iid] = {
            "id": iid,
            "prediction_error": pe,
            "salience": sal,
            "novelty": nov,
            "priority": raw_p ** self.alpha,
            "tick": t,
            "replays": self._items.get(iid, {}).get("replays", 0),
        }
        snap = dict(self._items[iid])
        while len(self._order) > self.capacity:
            victim = min(self._order, key=lambda k: (self._items[k]["priority"], self._items[k]["tick"], k))
            self._order.remove(victim)
            self._items.pop(victim, None)
        return dict(self._items.get(iid, snap))

    def sample(self, k, seed=17, beta=0.4):
        lim = _chk_tick(k, "k")
        b = _chk_finite(beta, "beta", lo=0.0, hi=1.0)
        if lim == 0 or not self._order:
            return []
        rng = Rng(seed)
        candidates = list(self._order)
        picked = []
        n = float(len(candidates))
        for _ in range(min(lim, len(candidates))):
            weights = [self._items[iid]["priority"] for iid in candidates]
            chosen = rng.weighted(candidates, weights)
            total_w = max(1e-12, sum(weights))
            prob = self._items[chosen]["priority"] / total_w
            is_weight = (n * prob) ** (-b)
            rec = dict(self._items[chosen])
            rec["is_weight"] = is_weight
            self._items[chosen]["replays"] += 1
            picked.append(rec)
            candidates.remove(chosen)
        return picked

    def remove(self, item_id):
        self._items.pop(item_id, None)
        self._order = [x for x in self._order if x != item_id]

    def export_state(self):
        return {
            "capacity": self.capacity,
            "alpha": self.alpha,
            "order": list(self._order),
            "items": {k: dict(v) for k, v in self._items.items()},
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("PrioritizedReplayBuffer state must be a dict")
        cap = data.get("capacity", 512)
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError("Invalid replay capacity")
        alpha = _chk_finite(data.get("alpha", 0.6), "alpha", lo=0.0, hi=2.0)
        raw_items = data.get("items", {})
        raw_order = data.get("order", [])
        if not isinstance(raw_items, dict) or not isinstance(raw_order, list):
            raise ValueError("Invalid PrioritizedReplayBuffer items/order")
        staged = PrioritizedReplayBuffer(capacity=cap, alpha=alpha)
        for iid in raw_order:
            if not isinstance(iid, str) or not iid.strip():
                raise ValueError("Replay order id must be non-empty string")
            raw = raw_items.get(iid)
            if raw is None:
                continue
            if not isinstance(raw, dict):
                raise ValueError("Replay item must be a dict")
            for req in ("prediction_error", "salience", "novelty", "tick"):
                if req not in raw:
                    raise ValueError(f"Missing replay field {req}")
            staged.push(
                iid,
                prediction_error=raw["prediction_error"],
                salience=raw["salience"],
                novelty=raw["novelty"],
                tick=raw["tick"],
            )
            staged._items[iid]["replays"] = _chk_tick(raw.get("replays", 0), "replays")
        self.capacity = staged.capacity
        self.alpha = staged.alpha
        self._order = staged._order
        self._items = staged._items


class ConsolidationEngine:
    """CLS sleep pass: prioritized replay, multi-episode abstraction, concept extraction, and MDL compression."""

    def __init__(self, min_support=2):
        if isinstance(min_support, bool) or not isinstance(min_support, int) or min_support < 2:
            raise ValueError("min_support must be int >= 2")
        self.min_support = int(min_support)

    def consolidate(self, episodes, replay_buffer=None, batch_size=24, seed=17, min_support=None):
        sup = self.min_support if min_support is None else min_support
        if isinstance(sup, bool) or not isinstance(sup, int) or sup < 2:
            raise ValueError("min_support must be int >= 2")
        lim = _chk_tick(batch_size, "batch_size")
        ep_map = {}
        for e in episodes:
            if not isinstance(e, dict):
                raise ValueError("Episode entry must be a dict")
            _ = _chk_finite(e.get("prediction_error", 0.0), "prediction_error", lo=0.0)
            _ = _chk_finite(e.get("salience", 0.5), "salience", lo=0.0, hi=1.0)
            if e.get("tampered"):
                continue
            if e.get("sha256") and e["sha256"] != _record_digest(e):
                continue
            ep_map[e["id"]] = e
        if not ep_map or lim == 0:
            return {
                "replayed_ids": [],
                "concepts": [],
                "abstractions": [],
                "assoc_edges": [],
                "raw_tokens": 0,
                "compression_ratio": 1.0,
            }

        if replay_buffer is not None:
            sampled = replay_buffer.sample(lim, seed=seed)
            replayed = [ep_map[s["id"]] for s in sampled if s["id"] in ep_map]
            if not replayed:
                replayed = list(ep_map.values())[:lim]
        else:
            ordered = sorted(
                ep_map.values(),
                key=lambda e: (-(float(e.get("prediction_error", 0.0)) + float(e.get("salience", 0.5))), -int(e.get("tick", 0)), e["id"]),
            )
            replayed = ordered[:lim]

        # Extract recurring co-occurring stems into concept clusters.
        stem_eps = {}
        ep_stems = {}
        raw_tokens = 0
        for ep in replayed:
            toks = [s for s in tokenize_stemmed(ep.get("text", "")) if s not in _STOP_STEMS]
            raw_tokens += max(1, len(toks))
            uniq = sorted(set(toks))
            ep_stems[ep["id"]] = uniq
            for s in uniq:
                stem_eps.setdefault(s, set()).add(ep["id"])

        concepts = []
        pair_counts = {}
        for eid, uniq in ep_stems.items():
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    pair = (uniq[i], uniq[j])
                    pair_counts.setdefault(pair, set()).add(eid)

        for (a, b), eids in sorted(pair_counts.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(eids) >= sup:
                concepts.append({
                    "concept_id": f"concept:{a}+{b}",
                    "terms": [a, b],
                    "support": len(eids),
                    "episode_ids": sorted(eids),
                })

        # Induce lifted relational abstractions: pairs/tuples of episodes sharing >= 2 invariant stems with varying slot fillers.
        abstractions = []
        seen_sig = set()
        replayed_ids = [e["id"] for e in replayed]
        for i in range(len(replayed)):
            for j in range(i + 1, len(replayed)):
                ei, ej = replayed[i], replayed[j]
                si, sj = set(ep_stems[ei["id"]]), set(ep_stems[ej["id"]])
                shared = sorted(si & sj)
                if len(shared) < 2:
                    continue
                sig = tuple(shared)
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                supporting = [
                    eid for eid, st in ep_stems.items() if sig and set(sig).issubset(set(st))
                ]
                if len(supporting) >= sup:
                    slots = {}
                    for eid in supporting:
                        diff = sorted(set(ep_stems[eid]) - set(sig))
                        slots[eid] = diff
                    abstractions.append({
                        "schema_id": f"abs:{_canon_hash(list(sig))[:12]}",
                        "invariants": list(sig),
                        "support": len(supporting),
                        "episode_ids": sorted(supporting),
                        "slot_bindings": slots,
                        "statement": " ".join(sig),
                    })

        # Prune strictly subsumed subset abstractions via greedy MDL set cover.
        abstractions.sort(key=lambda a: (-len(a["invariants"]) * a["support"], -a["support"], a["schema_id"]))
        selected_abstractions = []
        covered_eps = set()
        for abs_item in abstractions:
            eps_set = set(abs_item["episode_ids"])
            new_eps = eps_set - covered_eps
            if not new_eps and any(eps_set.issubset(set(prev["episode_ids"])) for prev in selected_abstractions):
                continue
            selected_abstractions.append(abs_item)
            covered_eps.update(eps_set)
        abstractions = selected_abstractions[:32]

        assoc_edges = []
        for abs_item in abstractions:
            for eid in abs_item["episode_ids"]:
                assoc_edges.append({"src": eid, "dst": abs_item["schema_id"], "weight": 0.85, "relation": "instantiates"})
            eids = abs_item["episode_ids"]
            for idx in range(len(eids) - 1):
                assoc_edges.append({"src": eids[idx], "dst": eids[idx + 1], "weight": 0.6, "relation": "shared_schema"})

        # Exact MDL compression: dictionary tokens (schema invariants) + 1 schema ref + slot residual per covered episode + uncovered raw tokens.
        if not abstractions:
            compression_ratio = 1.0
        else:
            best_cover = {}
            for abs_item in abstractions:
                inv_len = len(abs_item["invariants"])
                for eid in abs_item["episode_ids"]:
                    res_len = len(abs_item["slot_bindings"][eid])
                    prev = best_cover.get(eid)
                    if prev is None or res_len < prev[0]:
                        best_cover[eid] = (res_len, inv_len)
            dict_tokens = sum(len(a["invariants"]) for a in abstractions)
            covered_cost = sum(1 + res_len for res_len, _ in best_cover.values())
            uncovered = sum(len(ep_stems[eid]) for eid in replayed_ids if eid not in best_cover)
            compressed_cost = max(1, dict_tokens + covered_cost + uncovered)
            compression_ratio = max(1.0, float(raw_tokens) / float(compressed_cost))

        return {
            "replayed_ids": replayed_ids,
            "concepts": concepts[:32],
            "abstractions": abstractions[:32],
            "assoc_edges": assoc_edges,
            "raw_tokens": raw_tokens,
            "compression_ratio": round(compression_ratio, 4),
        }


class ForgettingPolicy:
    """Power-law + similarity-interference forgetting protecting milestones and high-utility cores."""

    def __init__(self, decay=0.5, interference_weight=0.25, floor=0.12):
        self.decay = _chk_finite(decay, "decay", lo=0.01, hi=3.0)
        self.interference_weight = _chk_finite(interference_weight, "interference_weight", lo=0.0, hi=2.0)
        self.floor = _chk_finite(floor, "floor", lo=0.0, hi=0.95)

    def evaluate(self, records, current_tick, temporal=None, capacity_cap=None):
        t_now = _chk_tick(current_tick, "current_tick")
        # Count stem-level competition across records to model retrieval/cue-overload interference.
        doc_stems = {r["id"]: set(tokenize_stemmed(r.get("text", ""))) - _STOP_STEMS for r in records}
        stem_freq = {}
        for stems in doc_stems.values():
            for s in stems:
                stem_freq[s] = stem_freq.get(s, 0) + 1

        scored = []
        retained_ids = []
        pruned_ids = []
        for r in records:
            rid = r["id"]
            if r.get("pinned") or r.get("milestone"):
                retained_ids.append(rid)
                scored.append({"id": rid, "retention": 1.0, "protected": True})
                continue
            elapsed = max(0, t_now - int(r.get("tick", 0)))
            stab = 10.0
            if temporal is not None and temporal.get(rid) is not None:
                rec_t = temporal.get(rid)
                stab = rec_t["stability"]
                elapsed = max(0, t_now - rec_t["access_ticks"][-1])
            ret = ebbinghaus_retention(elapsed, stability=stab, decay=self.decay)
            competitors = 0.0
            stems = doc_stems[rid]
            if stems:
                avg_comp = sum(max(0, stem_freq[s] - 1) for s in stems) / float(len(stems))
                competitors = min(6.0, avg_comp)
            interference = math.exp(-self.interference_weight * competitors)
            importance = _chk_finite(r.get("importance", r.get("confidence", 0.5)), "importance", lo=0.0, hi=1.0)
            eff = min(1.0, ret * interference * (0.65 + 0.7 * importance))
            if eff < self.floor:
                pruned_ids.append(rid)
            else:
                retained_ids.append(rid)
            scored.append({"id": rid, "retention": round(eff, 6), "protected": False})

        if capacity_cap is not None:
            cap = _chk_tick(capacity_cap, "capacity_cap")
            if len(retained_ids) > cap:
                score_map = {s["id"]: s for s in scored}
                protected = [rid for rid in retained_ids if score_map[rid]["protected"]]
                unprotected = sorted(
                    [rid for rid in retained_ids if not score_map[rid]["protected"]],
                    key=lambda rid: (-score_map[rid]["retention"], rid),
                )
                keep_unprot = max(0, cap - len(protected))
                overflow = unprotected[keep_unprot:]
                pruned_ids.extend(overflow)
                overflow_set = set(overflow)
                retained_ids = [rid for rid in retained_ids if rid not in overflow_set]

        return {"retained_ids": retained_ids, "pruned_ids": pruned_ids, "scores": scored}


class ReconsolidationEngine:
    """Nader/Dudai labile retrieval window gating Bayesian revision + hash-chained provenance history."""

    def __init__(self, lability_window=5, unlock_pe_threshold=0.75):
        self.lability_window = _chk_tick(lability_window, "lability_window")
        self.unlock_pe_threshold = _chk_finite(unlock_pe_threshold, "unlock_pe_threshold", lo=0.0, hi=1.0)
        self._records = {}

    def register_memory(self, mem_id, alpha=1.0, beta=1.0, content_hash="", tick=0):
        mid = _chk_non_empty_str(mem_id, "mem_id")
        a = _chk_finite(alpha, "alpha", lo=0.01)
        b = _chk_finite(beta, "beta", lo=0.01)
        t = _chk_tick(tick, "tick")
        self._records[mid] = {
            "mem_id": mid,
            "alpha": a,
            "beta": b,
            "version": 1,
            "labile_until": -1,
            "content_hash": str(content_hash),
            "revisions": [
                {
                    "version": 1,
                    "tick": t,
                    "alpha": a,
                    "beta": b,
                    "reason": "initial_consolidation",
                    "source_id": "origin",
                    "prev_hash": "",
                    "new_hash": str(content_hash),
                }
            ],
        }
        return dict(self._records[mid])

    def mark_retrieved(self, mem_id, tick):
        mid = _chk_non_empty_str(mem_id, "mem_id")
        t = _chk_tick(tick, "tick")
        rec = self._records.get(mid)
        if rec is None:
            return False
        rec["labile_until"] = t + self.lability_window
        return True

    def is_labile(self, mem_id, tick):
        t = _chk_tick(tick, "tick")
        rec = self._records.get(mem_id)
        return bool(rec is not None and rec["labile_until"] >= t)

    def apply_evidence(
        self,
        mem_id,
        tick,
        supports_claim,
        evidence_weight,
        source_id,
        new_hash="",
        prediction_error=0.0,
        note="",
    ):
        mid = _chk_non_empty_str(mem_id, "mem_id")
        t = _chk_tick(tick, "tick")
        if not isinstance(supports_claim, bool):
            raise ValueError("supports_claim must be bool")
        w = _chk_finite(evidence_weight, "evidence_weight", lo=0.0, hi=50.0)
        pe = _chk_finite(prediction_error, "prediction_error", lo=0.0, hi=1.0)
        src = _chk_non_empty_str(source_id, "source_id")
        rec = self._records.get(mid)
        if rec is None:
            raise KeyError(f"Unknown reconsolidation target: {mid}")
        unlocked_by_pe = pe >= self.unlock_pe_threshold
        if rec["labile_until"] < t and not unlocked_by_pe:
            return {
                "updated": False,
                "status": "locked_not_labile",
                "mem_id": mid,
                "confidence": rec["alpha"] / (rec["alpha"] + rec["beta"]),
                "version": rec["version"],
            }
        prev_hash = rec["content_hash"]
        if supports_claim:
            rec["alpha"] += w
        else:
            rec["beta"] += w
        rec["version"] += 1
        rec["content_hash"] = str(new_hash) if new_hash else _canon_hash({
            "mem_id": mid,
            "version": rec["version"],
            "alpha": round(rec["alpha"], 9),
            "beta": round(rec["beta"], 9),
            "prev_hash": prev_hash,
        })
        reason = "prediction_error_unlock" if (rec["labile_until"] < t and unlocked_by_pe) else "labile_reconsolidation"
        rec["labile_until"] = -1  # Restabilize immediately after reconsolidation completes.
        rec["revisions"].append({
            "version": rec["version"],
            "tick": t,
            "alpha": rec["alpha"],
            "beta": rec["beta"],
            "reason": f"{reason}:{note}" if note else reason,
            "source_id": src,
            "prev_hash": prev_hash,
            "new_hash": rec["content_hash"],
        })
        return {
            "updated": True,
            "status": reason,
            "mem_id": mid,
            "confidence": rec["alpha"] / (rec["alpha"] + rec["beta"]),
            "version": rec["version"],
            "revisions": list(rec["revisions"]),
        }

    def history(self, mem_id):
        rec = self._records.get(mem_id)
        return list(rec["revisions"]) if rec is not None else []

    def export_state(self):
        return {
            "lability_window": self.lability_window,
            "unlock_pe_threshold": self.unlock_pe_threshold,
            "records": {
                k: dict(v, revisions=[dict(r) for r in v["revisions"]])
                for k, v in self._records.items()
            },
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("ReconsolidationEngine state must be a dict")
        self.lability_window = _chk_tick(data.get("lability_window", 5), "lability_window")
        self.unlock_pe_threshold = _chk_finite(data.get("unlock_pe_threshold", 0.75), "unlock_pe_threshold", lo=0.0, hi=1.0)
        recs = data.get("records", {})
        if not isinstance(recs, dict):
            raise ValueError("Invalid reconsolidation records")
        loaded = {}
        for mid, rec in recs.items():
            if not isinstance(rec, dict):
                raise ValueError("Reconsolidation record must be a dict")
            revs = rec.get("revisions", [])
            if not isinstance(revs, list):
                raise ValueError("Invalid revisions list")
            lu = rec.get("labile_until")
            if isinstance(lu, bool) or not isinstance(lu, int):
                raise ValueError("Invalid labile_until")
            loaded[_chk_non_empty_str(mid)] = {
                "mem_id": _chk_non_empty_str(rec["mem_id"]),
                "alpha": _chk_finite(rec["alpha"], "alpha", lo=0.01),
                "beta": _chk_finite(rec["beta"], "beta", lo=0.01),
                "version": _chk_tick(rec["version"], "version"),
                "labile_until": int(lu),
                "content_hash": str(rec.get("content_hash", "")),
                "revisions": [dict(r) for r in revs],
            }
        self._records = loaded
