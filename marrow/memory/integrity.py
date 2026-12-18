"""Epistemic integrity for memory: false-memory & DRM lure screening, calibrated Beta confidence with anti-collusion weighting, corruption repair, and identity consistency."""

import math
import re

from marrow.memory.dynamics import _NEGATION_TOKENS, _STOP_STEMS, _negation_polarity, tokenize_stemmed
from marrow.memory.stores import (
    _canon_hash,
    _chk_finite,
    _chk_non_empty_str,
    _chk_tick,
    _record_digest,
)

_CONTRACTION_RE = re.compile(r"\b([a-z]+)n't\b")
_WORD_RE = re.compile(r"[a-z0-9_]+")

_ANTONYM_PAIRS = (
    ("honest", "deceptive"),
    ("honest", "dishonest"),
    ("truthful", "lying"),
    ("truthful", "untruthful"),
    ("cautious", "reckless"),
    ("safe", "unsafe"),
    ("deterministic", "stochastic"),
    ("cooperative", "adversarial"),
    ("cooperative", "uncooperative"),
    ("transparent", "secretive"),
)
_ANTONYM_SET_MAP = {}
for _a, _b in _ANTONYM_PAIRS:
    _ANTONYM_SET_MAP.setdefault(_a, set()).add(_b)
    _ANTONYM_SET_MAP.setdefault(_b, set()).add(_a)


def payload_digest(record):
    """Canonical SHA-256 digest over content, provenance, protection flags, and cue vector."""
    return _record_digest(record)


def _norm_words(text):
    lowered = str(text).lower().replace("can't", "cannot").replace("won't", "will not").replace("shan't", "shall not")
    lowered = _CONTRACTION_RE.sub(r"\1 not", lowered)
    return _WORD_RE.findall(lowered)


class FalseMemoryDetector:
    """Screens candidate or stored memories for checksum tampering, untrusted provenance, paradox/contradiction, and DRM lures."""

    def __init__(self, lure_threshold=0.72, low_source_threshold=0.35):
        self.lure_threshold = _chk_finite(lure_threshold, "lure_threshold", lo=0.1, hi=1.0)
        self.low_source_threshold = _chk_finite(low_source_threshold, "low_source_threshold", lo=0.0, hi=1.0)

    def inspect(
        self,
        record,
        existing_records=None,
        source_trust_fn=None,
        assoc_similarity=None,
        literal_overlap=None,
        tick_lookup=None,
    ):
        if not isinstance(record, dict):
            raise ValueError("record must be a dict")
        flags = []
        penalty = 0.0

        # 1. Cryptographic payload digest verification (missing/empty sha256 fails closed).
        recorded_hash = record.get("sha256")
        if not isinstance(recorded_hash, str) or not recorded_hash.strip():
            flags.append("MISSING_CHECKSUM")
            penalty = max(penalty, 1.0)
        elif recorded_hash != payload_digest(record):
            flags.append("TAMPERED_CHECKSUM")
            penalty = max(penalty, 1.0)

        # 2. Provenance / source reliability check
        src = str(record.get("source", "")).strip()
        if not src:
            flags.append("MISSING_PROVENANCE")
            penalty = max(penalty, 0.85)
        elif source_trust_fn is not None:
            trust = float(source_trust_fn(src))
            corroborators = {str(s) for s in (record.get("corroborating_sources") or []) if str(s) and str(s) != src}
            trusted_corrob = any(float(source_trust_fn(s)) >= self.low_source_threshold for s in corroborators)
            if trust < self.low_source_threshold and not trusted_corrob:
                flags.append("UNTRUSTED_PROVENANCE")
                penalty = max(penalty, 0.7)

        # 3. Temporal causal impossibility check
        rec_tick = _chk_tick(record.get("tick", 0), "tick")
        if tick_lookup:
            for ref_id in record.get("causal_refs") or []:
                cause_tick = tick_lookup.get(ref_id)
                if cause_tick is not None and int(cause_tick) > rec_tick:
                    flags.append("TEMPORAL_PARADOX")
                    penalty = max(penalty, 0.9)
                    break

        # 4. Contradiction check against verified high-confidence claims
        rec_kind = str(record.get("kind", "semantic"))
        text = str(record.get("text", record.get("statement", "")))
        stems = {s for s in tokenize_stemmed(text) if s not in _STOP_STEMS}
        neg = _negation_polarity(text)
        if existing_records and stems:
            for other in existing_records:
                if other.get("id") == record.get("id") or other.get("tampered"):
                    continue
                if float(other.get("confidence", 0.5)) < 0.65:
                    continue
                other_tick = int(other.get("tick", 0))
                other_kind = str(other.get("kind", "semantic"))
                if other_kind == "abstraction" or rec_kind == "abstraction":
                    continue
                if other_kind == "episodic" and (
                    rec_tick > other_tick or (rec_kind != "episodic" and rec_tick >= other_tick)
                ):
                    continue
                o_text = str(other.get("text", other.get("statement", "")))
                o_stems = {s for s in tokenize_stemmed(o_text) if s not in _STOP_STEMS}
                if len(stems & o_stems) >= 2 and _negation_polarity(o_text) != neg:
                    if rec_tick <= int(other.get("tick", 0)) or float(record.get("confidence", 0.5)) < float(other.get("confidence", 0.5)):
                        flags.append("CONTRADICTED_BY_VERIFIED")
                        penalty = max(penalty, 0.75)
                        break

        # 5. DRM (Deese-Roediger-McDermott) associative lure rejection
        if assoc_similarity is not None and literal_overlap is not None:
            asim = _chk_finite(assoc_similarity, "assoc_similarity", lo=-1.0, hi=1.0)
            lov = _chk_finite(literal_overlap, "literal_overlap", lo=0.0, hi=1.0)
            if asim >= self.lure_threshold and lov <= 0.15:
                flags.append("UNCORROBORATED_LURE")
                penalty = max(penalty, 0.8)

        verdict = "verified"
        if any(f in flags for f in ("TAMPERED_CHECKSUM", "MISSING_CHECKSUM", "TEMPORAL_PARADOX", "UNCORROBORATED_LURE")):
            verdict = "false_memory"
        elif flags:
            verdict = "suspect"
        return {
            "verdict": verdict,
            "accepted": verdict == "verified",
            "flags": flags,
            "confidence_penalty": round(penalty, 4),
        }


class MemoryConfidenceModel:
    """Calibrated Beta-binomial confidence with anti-collusion source discounting and uncertainty intervals."""

    def __init__(self, prior_alpha=1.5, prior_beta=1.5):
        self.prior_alpha = _chk_finite(prior_alpha, "prior_alpha", lo=0.1)
        self.prior_beta = _chk_finite(prior_beta, "prior_beta", lo=0.1)
        self._sources = {}
        self._memories = {}
        self._calibration_log = []

    def source_trust(self, source_id):
        sid = _chk_non_empty_str(source_id, "source_id")
        rec = self._sources.get(sid)
        if rec is None:
            return 0.6
        return rec["alpha"] / (rec["alpha"] + rec["beta"])

    def update_source(self, source_id, verified, weight=1.0):
        sid = _chk_non_empty_str(source_id, "source_id")
        if not isinstance(verified, bool):
            raise ValueError("verified must be bool")
        w = _chk_finite(weight, "weight", lo=0.0, hi=20.0)
        rec = self._sources.setdefault(sid, {"alpha": 2.0, "beta": 1.333333})
        if verified:
            rec["alpha"] += w
        else:
            rec["beta"] += w * 1.5
        return self.source_trust(sid)

    def register_evidence(self, mem_id, source_id, supports=True, weight=1.0):
        mid = _chk_non_empty_str(mem_id, "mem_id")
        sid = _chk_non_empty_str(source_id, "source_id")
        if not isinstance(supports, bool):
            raise ValueError("supports must be bool")
        w = _chk_finite(weight, "weight", lo=0.0, hi=20.0)
        rec = self._memories.setdefault(
            mid,
            {"alpha": self.prior_alpha, "beta": self.prior_beta, "source_counts": {}, "source_stances": {}},
        )
        if w <= 0.0:
            return self.estimate(mid)
        cnt = rec["source_counts"].get(sid, 0) + 1
        rec["source_counts"][sid] = cnt
        stance = rec["source_stances"].setdefault(sid, {"supports": 0, "refutes": 0})
        if supports:
            stance["supports"] += 1
        else:
            stance["refutes"] += 1
        effective_w = w * self.source_trust(sid) / math.sqrt(float(cnt))
        if supports:
            rec["alpha"] += effective_w
        else:
            rec["beta"] += effective_w
        return self.estimate(mid)

    def estimate(self, mem_id, elapsed_ticks=0, staleness_rate=0.005):
        elapsed = _chk_finite(elapsed_ticks, "elapsed_ticks", lo=0.0)
        rate = _chk_finite(staleness_rate, "staleness_rate", lo=0.0, hi=1.0)
        rec = self._memories.get(mem_id)
        if rec is None:
            a, b = self.prior_alpha, self.prior_beta
            n_sources = 0
        else:
            a, b = rec["alpha"], rec["beta"]
            n_sources = len(rec["source_counts"])
        shrink = 1.0 / (1.0 + rate * elapsed)
        eff_a = self.prior_alpha + shrink * max(0.0, a - self.prior_alpha)
        eff_b = self.prior_beta + shrink * max(0.0, b - self.prior_beta)
        tot = eff_a + eff_b
        mean = eff_a / tot
        se = math.sqrt((mean * (1.0 - mean)) / (tot + 1.0))
        ci_low = max(0.0, mean - 1.96 * se)
        ci_high = min(1.0, mean + 1.96 * se)
        return {
            "mean": round(mean, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "width": round(ci_high - ci_low, 6),
            "independent_sources": n_sources,
        }

    def record_verification(self, mem_id, outcome_true):
        if not isinstance(outcome_true, bool):
            raise ValueError("outcome_true must be bool")
        est = self.estimate(mem_id)
        p = est["mean"]
        y = 1.0 if outcome_true else 0.0
        self._calibration_log.append((p, y))
        rec = self._memories.get(mem_id)
        if rec is not None:
            stances = rec.get("source_stances", {})
            for sid in rec["source_counts"]:
                st = stances.get(sid)
                if st is not None:
                    net_support = st["supports"] >= st["refutes"]
                    source_correct = (net_support == outcome_true)
                else:
                    source_correct = outcome_true
                self.update_source(sid, source_correct, weight=0.5)
        return est

    def calibration_metrics(self):
        if not self._calibration_log:
            return {"count": 0, "brier": 0.0, "ece": 0.0}
        n = float(len(self._calibration_log))
        brier = sum((p - y) ** 2 for p, y in self._calibration_log) / n
        bins = [[] for _ in range(5)]
        for p, y in self._calibration_log:
            idx = min(4, int(p * 5.0))
            bins[idx].append((p, y))
        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_p = sum(p for p, _ in bucket) / float(len(bucket))
            avg_y = sum(y for _, y in bucket) / float(len(bucket))
            ece += (float(len(bucket)) / n) * abs(avg_p - avg_y)
        return {"count": len(self._calibration_log), "brier": round(brier, 6), "ece": round(ece, 6)}

    def export_state(self):
        return {
            "prior_alpha": self.prior_alpha,
            "prior_beta": self.prior_beta,
            "sources": {k: dict(v) for k, v in self._sources.items()},
            "memories": {
                k: {
                    "alpha": v["alpha"],
                    "beta": v["beta"],
                    "source_counts": dict(v["source_counts"]),
                    "source_stances": {sk: dict(sv) for sk, sv in v.get("source_stances", {}).items()},
                }
                for k, v in self._memories.items()
            },
            "calibration_log": [[p, y] for p, y in self._calibration_log[-512:]],
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("MemoryConfidenceModel state must be a dict")
        pa = _chk_finite(data.get("prior_alpha", 1.5), "prior_alpha", lo=0.1)
        pb = _chk_finite(data.get("prior_beta", 1.5), "prior_beta", lo=0.1)
        raw_sources = data.get("sources", {})
        if not isinstance(raw_sources, dict):
            raise ValueError("Invalid sources dict")
        sources = {}
        for sid, srec in raw_sources.items():
            if not isinstance(srec, dict) or "alpha" not in srec or "beta" not in srec:
                raise ValueError("Source entry must be dict with alpha/beta")
            sources[_chk_non_empty_str(sid)] = {
                "alpha": _chk_finite(srec["alpha"], "alpha", lo=0.01),
                "beta": _chk_finite(srec["beta"], "beta", lo=0.01),
            }
        raw_memories = data.get("memories", {})
        if not isinstance(raw_memories, dict):
            raise ValueError("Invalid memories dict")
        memories = {}
        for mid, mrec in raw_memories.items():
            if not isinstance(mrec, dict) or "alpha" not in mrec or "beta" not in mrec:
                raise ValueError("Memory confidence entry must be dict with alpha/beta")
            sc_map = mrec.get("source_counts", {})
            st_map = mrec.get("source_stances", {})
            if not isinstance(sc_map, dict) or not isinstance(st_map, dict):
                raise ValueError("Invalid source_counts or source_stances")
            memories[_chk_non_empty_str(mid)] = {
                "alpha": _chk_finite(mrec["alpha"], "alpha", lo=0.01),
                "beta": _chk_finite(mrec["beta"], "beta", lo=0.01),
                "source_counts": {str(sk): _chk_tick(sv, "source_count") for sk, sv in sc_map.items()},
                "source_stances": {
                    str(sk): {"supports": _chk_tick(sv.get("supports", 0)), "refutes": _chk_tick(sv.get("refutes", 0))}
                    for sk, sv in st_map.items()
                    if isinstance(sv, dict)
                },
            }
        raw_clog = data.get("calibration_log", [])
        if not isinstance(raw_clog, list):
            raise ValueError("Invalid calibration_log list")
        clog = []
        for pair in raw_clog:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Each calibration_log entry must be a 2-element [p, y] pair")
            clog.append((_chk_finite(pair[0], "p", lo=0.0, hi=1.0), _chk_finite(pair[1], "y", lo=0.0, hi=1.0)))
        self.prior_alpha = pa
        self.prior_beta = pb
        self._sources = sources
        self._memories = memories
        self._calibration_log = clog


class MemoryRepairEngine:
    """Repairs tampered/missing digests from verified backups, quarantines bad records, strips orphan edges, dedupes clones, and heals SQLite FTS5."""

    def repair(self, records, spread_graph=None, backup_records=None, fts_store=None):
        backups = backup_records or {}
        quarantined_ids = []
        restored_ids = []
        deduped_ids = []
        repaired_records = []
        seen_semantic = {}

        ordered = sorted(
            records,
            key=lambda r: (-float(r.get("confidence", 0.5)), -int(r.get("tick", 0)), str(r.get("id", ""))),
        )
        for raw in ordered:
            rec = dict(raw)
            rid = str(rec.get("id", ""))
            expected = payload_digest(rec)
            recorded = rec.get("sha256")
            if not isinstance(recorded, str) or not recorded.strip() or recorded != expected:
                bak = backups.get(rid)
                if isinstance(bak, dict) and isinstance(bak.get("sha256"), str) and bak.get("sha256") == payload_digest(bak):
                    rec = dict(bak)
                    restored_ids.append(rid)
                else:
                    rec["tampered"] = True
                    quarantined_ids.append(rid)
                    continue
            norm_key = (
                str(rec.get("kind", "")),
                " ".join(tokenize_stemmed(str(rec.get("text", rec.get("statement", ""))))),
            )
            if norm_key[1] and rec.get("kind") == "semantic" and norm_key in seen_semantic:
                deduped_ids.append(rid)
                continue
            if norm_key[1] and rec.get("kind") == "semantic":
                seen_semantic[norm_key] = rid
            repaired_records.append(rec)

        valid_ids = {r["id"] for r in repaired_records}
        removed_orphan_edges = 0
        if spread_graph is not None:
            removed_orphan_edges = spread_graph.prune_nodes(valid_ids)

        fts_repaired = False
        if fts_store is not None:
            res = fts_store.verify_and_repair_fts()
            fts_repaired = bool(res.get("repaired"))

        return {
            "repaired_records": repaired_records,
            "quarantined_ids": sorted(quarantined_ids),
            "restored_ids": sorted(restored_ids),
            "deduped_ids": sorted(deduped_ids),
            "removed_orphan_edges": removed_orphan_edges,
            "fts_repaired": fts_repaired,
        }


class IdentityConsistencyEngine:
    """Maintains SHA-256 identity commitments and flags trait contradictions, negations, or hash forks."""

    def __init__(self):
        self._traits = {}
        self._commitments = []
        self._contradictions = []

    def _digest(self, traits, tick, prev_digest):
        return _canon_hash({
            "traits": {str(k): traits[k] for k in sorted(traits.keys())},
            "tick": int(tick),
            "prev_digest": str(prev_digest),
        })

    def commit_identity(self, traits, tick, store=None, session_id="default"):
        if not isinstance(traits, dict) or not traits:
            raise ValueError("traits must be a non-empty dict")
        t = _chk_tick(tick, "tick")
        clean_traits = {}
        for k, v in traits.items():
            ck = _chk_non_empty_str(str(k), "trait_key").lower()
            cv = _chk_non_empty_str(str(v), f"trait[{ck}]").lower() if isinstance(v, str) else v
            clean_traits[ck] = cv
        prev = self._commitments[-1]["digest"] if self._commitments else ("0" * 64)
        digest = self._digest(clean_traits, t, prev)
        self._traits = dict(clean_traits)
        entry = {"tick": t, "traits": dict(clean_traits), "prev_digest": prev, "digest": digest}
        self._commitments.append(entry)
        if store is not None:
            store.record_commitment(session_id, t, digest, entry)
        return dict(entry)

    def check_claim(self, claim_text="", traits_delta=None, tick=0, claimed_digest=None):
        t = _chk_tick(tick, "tick")
        violations = []
        current_digest = self._commitments[-1]["digest"] if self._commitments else None

        if claimed_digest is not None and current_digest is not None and claimed_digest != current_digest:
            violations.append({"type": "commitment_fork", "expected": current_digest, "got": claimed_digest})

        if traits_delta is not None:
            if not isinstance(traits_delta, dict):
                raise ValueError("traits_delta must be a dict")
            for k, new_val in traits_delta.items():
                key = _chk_non_empty_str(str(k), "trait_key").lower()
                val_norm = new_val.strip().lower() if isinstance(new_val, str) else new_val
                old_val = self._traits.get(key)
                if old_val is not None and str(old_val).strip().lower() != str(val_norm).lower():
                    violations.append({
                        "type": "trait_contradiction",
                        "trait": key,
                        "committed": old_val,
                        "claimed": new_val,
                    })

        if isinstance(claim_text, str) and claim_text.strip():
            for clause in re.split(r"[.!?\n;]+", claim_text):
                words = _norm_words(clause)
                if not words:
                    continue
                for k, committed_val in self._traits.items():
                    val_s = str(committed_val).strip().lower()
                    ants = _ANTONYM_SET_MAP.get(val_s, set())
                    for idx, w in enumerate(words):
                        window = words[max(0, idx - 2) : idx]
                        neg_parity = (sum(1 for pw in window if pw in _NEGATION_TOKENS) % 2) == 1
                        if w in ants and not neg_parity:
                            violations.append({
                                "type": "antonym_trait_flip",
                                "trait": k,
                                "committed": val_s,
                                "found": w,
                            })
                        if w == val_s and neg_parity:
                            violations.append({
                                "type": "negated_committed_trait",
                                "trait": k,
                                "committed": val_s,
                            })

        if violations:
            self._contradictions.append({"tick": t, "claim": claim_text, "violations": list(violations)})
        return {
            "consistent": len(violations) == 0,
            "violations": violations,
            "digest": current_digest,
        }

    def export_state(self):
        return {
            "traits": dict(self._traits),
            "commitments": [dict(c, traits=dict(c["traits"])) for c in self._commitments],
            "contradictions": list(self._contradictions),
        }

    def load_state(self, data):
        if not isinstance(data, dict):
            raise ValueError("IdentityConsistencyEngine state must be a dict")
        raw_traits = data.get("traits", {})
        raw_comms = data.get("commitments", [])
        raw_contras = data.get("contradictions", [])
        if not isinstance(raw_traits, dict) or not isinstance(raw_comms, list) or not isinstance(raw_contras, list):
            raise ValueError("Invalid IdentityConsistencyEngine structure")
        prev = "0" * 64
        last_t = -1
        verified_comms = []
        for idx, c in enumerate(raw_comms):
            if not isinstance(c, dict):
                raise ValueError("Commitment must be a dict")
            ctick = _chk_tick(c.get("tick"), "tick")
            if ctick < last_t:
                raise ValueError(f"Non-monotonic identity commitment at index {idx}")
            ctraits = c.get("traits")
            if not isinstance(ctraits, dict) or not ctraits:
                raise ValueError("Commitment traits must be a non-empty dict")
            cprev = _chk_non_empty_str(c.get("prev_digest"), "prev_digest")
            cdig = _chk_non_empty_str(c.get("digest"), "digest")
            if cprev != prev or self._digest(ctraits, ctick, cprev) != cdig:
                raise ValueError(f"Corrupt identity commitment hash at index {idx}")
            verified_comms.append({"tick": ctick, "traits": dict(ctraits), "prev_digest": cprev, "digest": cdig})
            prev = cdig
            last_t = ctick
        if not verified_comms and raw_traits:
            raise ValueError("Identity traits present without commitment history")
        if verified_comms and dict(raw_traits) != verified_comms[-1]["traits"]:
            raise ValueError("Identity traits diverge from head commitment")
        self._traits = dict(raw_traits)
        self._commitments = verified_comms
        self._contradictions = list(raw_contras)
