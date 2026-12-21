"""Factored predictive hypotheses with prequential scoring. Contract: contracts/epistemic/hypotheses.md"""

import json
import math
from collections import defaultdict


def extract_action_schema(action):
    """Lift a concrete action string into (verb, roles_dict)."""
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a non-empty string")
    tokens = action.strip().split()
    verb = tokens[0]
    roles = {}
    if len(tokens) == 2:
        roles["target"] = tokens[1]
    elif len(tokens) >= 3:
        roles["target"] = tokens[1]
        roles["arg"] = " ".join(tokens[2:])
    return verb, roles


def extract_factored_features(observation, target_entity=None):
    """Extract normalized entity-agnostic features from an Observation."""
    entities = getattr(observation, "entities", None)
    if entities is None and isinstance(observation, dict):
        entities = observation.get("entities", {})
    if not isinstance(entities, dict):
        raise ValueError("observation must expose an entities dict")

    features = {}
    if target_entity and target_entity in entities and isinstance(entities[target_entity], dict):
        for key, val in sorted(entities[target_entity].items()):
            features[f"target.{key}"] = str(val)
        return features

    for entity_name, attrs in sorted(entities.items()):
        if not isinstance(attrs, dict):
            continue
        for key, val in sorted(attrs.items()):
            features[f"{entity_name}.{key}"] = str(val)
    return features


def _obs_domain_tag(entities):
    """Derive structural namespace tag strictly from agent-visible entity structure."""
    if not isinstance(entities, dict) or not entities:
        return "stateless"
    if "goal" in entities:
        return "relational"
    if "ee" in entities or "block" in entities:
        return "embodied"
    if "informants" in entities:
        return "social"
    if "workspace" in entities:
        return "workspace"
    first_attrs = next((sorted(v.keys()) for v in entities.values() if isinstance(v, dict) and v), ())
    core = tuple(str(k) for k in first_attrs if not str(k).startswith("kv_"))
    return "ent:" + ",".join(core) if core else "ent"


class HypothesisEngine:
    """Factored predictive hypothesis engine with prequential scoring & abstention."""

    def __init__(self, alpha_prior=0.5, min_eff_support=3.0, max_abstention_entropy=0.95):
        if alpha_prior <= 0 or min_eff_support < 1.0 or max_abstention_entropy <= 0:
            raise ValueError("invalid HypothesisEngine hyperparameters")
        self.alpha_prior = float(alpha_prior)
        self.min_eff_support = float(min_eff_support)
        self.max_abstention_entropy = float(max_abstention_entropy)
        self._hypotheses = {}
        self._by_canonical = {}
        self._by_verb = defaultdict(list)
        self._active_features = None  # optional feature mask set by MDL abstraction
        self._masked_prefixes = None
        self._domain_masks = {}

    def set_feature_mask(self, allowed_features, masked_prefixes=None, domain_tag=None):
        """Restrict scope keys to `allowed_features` (or None for all features), optionally scoped by `domain_tag`."""
        if allowed_features is None:
            if domain_tag is None:
                self._active_features = None
                self._masked_prefixes = None
                self._domain_masks.clear()
            else:
                self._domain_masks.pop(domain_tag, None)
                if self._domain_masks:
                    self._active_features = frozenset().union(*(m for m, _ in self._domain_masks.values()))
                else:
                    self._active_features = None
        else:
            fset = frozenset(allowed_features)
            pset = frozenset(masked_prefixes) if masked_prefixes is not None else None
            if domain_tag is not None:
                self._domain_masks[domain_tag] = (fset, pset)
                self._active_features = frozenset().union(*(m for m, _ in self._domain_masks.values()))
                self._masked_prefixes = pset
            else:
                self._active_features = fset
                self._masked_prefixes = pset

    def _scope_for(self, observation, action, return_domain=False):
        entities = getattr(observation, "entities", None)
        if entities is None and isinstance(observation, dict):
            entities = observation.get("entities", {})
        dom_tag = _obs_domain_tag(entities)
        if dom_tag in self._domain_masks:
            active_mask, masked_pref = self._domain_masks[dom_tag]
        elif self._domain_masks:
            active_mask, masked_pref = None, None
        else:
            active_mask, masked_pref = self._active_features, self._masked_prefixes

        if isinstance(entities, dict) and "goal" in entities:
            from marrow.epistemic.text_grounding import lift_action_roles

            verb_schema, lifted = lift_action_roles(observation, action)
            if active_mask is not None:
                lifted = {
                    k: v for k, v in lifted.items()
                    if k in active_mask
                    or (masked_pref is not None and k.split(".", 1)[0] not in masked_pref)
                }
            return (verb_schema, lifted, dom_tag) if return_domain else (verb_schema, lifted)

        verb, roles = extract_action_schema(action)
        target = roles.get("target")
        features = extract_factored_features(observation, target_entity=target)
        if active_mask is not None:
            features = {
                k: v for k, v in features.items()
                if k in active_mask
                or (masked_pref is not None and k.split(".", 1)[0] not in masked_pref)
            }
        # Include arg when verb has a non-entity argument (e.g. submit conductive).
        if "arg" in roles:
            features["action.arg"] = roles["arg"]
        return (verb, features, dom_tag) if return_domain else (verb, features)

    @staticmethod
    def _hypothesis_id(verb, scope):
        canonical = json.dumps({"v": verb, "s": scope}, sort_keys=True, separators=(",", ":"))
        return f"hyp:{verb}:{hash(canonical) & 0xffffffff:08x}:{len(scope)}"

    def _get_or_init(self, verb, scope, domain_tag="stateless"):
        canonical = json.dumps({"d": domain_tag, "v": verb, "s": scope}, sort_keys=True, separators=(",", ":"))
        existing = self._by_canonical.get(canonical)
        if existing is not None:
            return existing
        hid = f"hyp:{verb}:{len(self._hypotheses) + 1}"
        rec = {
            "id": hid,
            "canonical": canonical,
            "domain_tag": domain_tag,
            "action_schema": verb,
            "scope": dict(scope),
            "counts": defaultdict(float),
            "episodes": set(),
            "n_obs": 0,
            "n_int": 0,
            "n_eff": 0.0,
            "preq_nll": 0.0,
            "preq_brier": 0.0,
            "preq_count": 0,
            "updated_tick": 0,
        }
        self._hypotheses[hid] = rec
        self._by_canonical[canonical] = rec
        self._by_verb[verb].append(rec)
        return rec

    def _distribution(self, rec, candidate_labels=None):
        counts = rec["counts"]
        labels = sorted(set(counts.keys()) | set(candidate_labels or ()))
        if not labels:
            return {}
        k = max(2, len(labels))
        total = sum(counts.values()) + k * self.alpha_prior
        return {lbl: (counts.get(lbl, 0.0) + self.alpha_prior) / total for lbl in labels}

    @staticmethod
    def _normalized_entropy(probs):
        if not probs:
            return 1.0
        if len(probs) == 1:
            return 0.0
        ent = -sum(p * math.log(p) for p in probs.values() if p > 0.0)
        return ent / math.log(len(probs))

    def predict(self, observation, action):
        """Return predictive distribution and abstention status for (observation, action)."""
        verb, scope, dom_tag = self._scope_for(observation, action, return_domain=True)
        canonical = json.dumps({"d": dom_tag, "v": verb, "s": scope}, sort_keys=True, separators=(",", ":"))
        exact = self._by_canonical.get(canonical)
        if exact is not None:
            probs = self._distribution(exact)
            norm_ent = self._normalized_entropy(probs)
            status = (
                "known"
                if exact["n_eff"] >= self.min_eff_support and norm_ent <= self.max_abstention_entropy
                else "unknown"
            )
            return {
                "status": status,
                "hypothesis_id": exact["id"],
                "action_schema": verb,
                "probs": probs,
                "n_eff": exact["n_eff"],
                "n_int": exact["n_int"],
                "n_obs": exact["n_obs"],
                "norm_entropy": norm_ent,
            }

        # Fallback: aggregate matching partial scopes for the same verb+domain with >= min_eff_support.
        matching = [
            rec for rec in self._by_verb.get(verb, ())
            if rec.get("domain_tag", dom_tag) == dom_tag
            and all(scope.get(k) == v for k, v in rec["scope"].items())
            and rec["n_eff"] > 0
        ]
        if not matching:
            return {
                "status": "unknown",
                "hypothesis_id": None,
                "action_schema": verb,
                "probs": {},
                "n_eff": 0.0,
                "n_int": 0,
                "n_obs": 0,
                "norm_entropy": 1.0,
            }

        agg_counts = defaultdict(float)
        episodes = set()
        n_int = 0
        n_obs = 0
        for rec in matching:
            for lbl, cnt in rec["counts"].items():
                agg_counts[lbl] += cnt
            episodes.update(rec["episodes"])
            n_int += rec["n_int"]
            n_obs += rec["n_obs"]
        n_eff = float(len(episodes))
        labels = sorted(agg_counts.keys())
        k = max(2, len(labels))
        total = sum(agg_counts.values()) + k * self.alpha_prior
        probs = {lbl: (agg_counts[lbl] + self.alpha_prior) / total for lbl in labels}
        norm_ent = self._normalized_entropy(probs)
        status = (
            "known"
            if n_eff >= self.min_eff_support and norm_ent <= self.max_abstention_entropy
            else "unknown"
        )
        return {
            "status": status,
            "hypothesis_id": f"agg:{verb}",
            "action_schema": verb,
            "probs": probs,
            "n_eff": n_eff,
            "n_int": n_int,
            "n_obs": n_obs,
            "norm_entropy": norm_ent,
        }

    def observe_transition(
        self, pre_obs, action, outcome_label, episode_id, is_intervention=True, tick=0
    ):
        """Score prequentially BEFORE updating counts, then assimilate the transition."""
        if not isinstance(outcome_label, str) or not outcome_label.strip():
            raise ValueError("outcome_label must be a non-empty string")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")

        verb, scope, dom_tag = self._scope_for(pre_obs, action, return_domain=True)
        rec = self._get_or_init(verb, scope, domain_tag=dom_tag)

        # 1. Strictly out-of-sample prequential evaluation before updating counts.
        probs = self._distribution(rec, candidate_labels=(outcome_label,))
        p_true = max(1e-9, probs.get(outcome_label, 1.0 / max(2, len(probs) or 2)))
        nll = -math.log(p_true)
        brier = sum(
            (p - (1.0 if lbl == outcome_label else 0.0)) ** 2
            for lbl, p in probs.items()
        )
        rec["preq_nll"] += nll
        rec["preq_brier"] += brier
        rec["preq_count"] += 1

        # 2. Update support (cluster-adjusted n_eff counts distinct episodes).
        rec["counts"][outcome_label] += 1.0
        rec["episodes"].add(episode_id)
        rec["n_eff"] = float(len(rec["episodes"]))
        if is_intervention:
            rec["n_int"] += 1
        else:
            rec["n_obs"] += 1
        rec["updated_tick"] = int(tick)
        return {
            "hypothesis_id": rec["id"],
            "preq_nll": nll,
            "preq_brier": brier,
            "n_eff": rec["n_eff"],
        }

    def summary(self):
        """Return aggregate prequential NLL, Brier, and hypothesis counts."""
        total_count = sum(r["preq_count"] for r in self._hypotheses.values())
        total_nll = sum(r["preq_nll"] for r in self._hypotheses.values())
        total_brier = sum(r["preq_brier"] for r in self._hypotheses.values())
        return {
            "hypothesis_count": len(self._hypotheses),
            "preq_observations": total_count,
            "mean_preq_nll": (total_nll / total_count) if total_count else None,
            "mean_preq_brier": (total_brier / total_count) if total_count else None,
            "active_feature_mask": (
                sorted(self._active_features) if self._active_features is not None else None
            ),
        }

    def export_records(self):
        """Export serializable hypothesis records for SQLiteStore persistence."""
        return [
            {
                "id": rec["id"],
                "domain_tag": rec.get("domain_tag", "stateless"),
                "scope": dict(rec["scope"]),
                "action_schema": rec["action_schema"],
                "counts": dict(rec["counts"]),
                "n_obs": rec["n_obs"],
                "n_int": rec["n_int"],
                "n_eff": rec["n_eff"],
                "preq_nll": rec["preq_nll"],
                "preq_brier": rec["preq_brier"],
                "updated_tick": rec["updated_tick"],
            }
            for rec in self._hypotheses.values()
        ]

    def load_records(self, records):
        """Restore hypotheses from stored records."""
        self._hypotheses.clear()
        self._by_canonical.clear()
        self._by_verb.clear()
        for row in records:
            verb = row["action_schema"]
            dom_tag = row.get("domain_tag", "stateless")
            scope = dict(row["scope"])
            canonical = json.dumps({"d": dom_tag, "v": verb, "s": scope}, sort_keys=True, separators=(",", ":"))
            counts = defaultdict(float)
            for k, v in row.get("counts", {}).items():
                counts[k] = float(v)
            rec = {
                "id": row["id"],
                "canonical": canonical,
                "domain_tag": dom_tag,
                "action_schema": verb,
                "scope": scope,
                "counts": counts,
                "episodes": {f"restored-{i}" for i in range(int(row.get("n_eff", 0)))},
                "n_obs": int(row.get("n_obs", 0)),
                "n_int": int(row.get("n_int", 0)),
                "n_eff": float(row.get("n_eff", 0.0)),
                "preq_nll": float(row.get("preq_nll", 0.0)),
                "preq_brier": float(row.get("preq_brier", 0.0)),
                "preq_count": int(sum(counts.values())),
                "updated_tick": int(row.get("updated_tick", 0)),
            }
            self._hypotheses[row["id"]] = rec
            self._by_canonical[canonical] = rec
            self._by_verb[verb].append(rec)
