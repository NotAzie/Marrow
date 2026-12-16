"""Declarative typed `FrameSchema`/`SchemaLibrary` and variable-lifted `ProceduralSchema`/`ProcedureInducer`. Contract: contracts/representation/schemas.md"""

from collections import defaultdict
from marrow.epistemic.text_grounding import parse_connect_ports, parse_relational_action

_VALID_CONSTRAINT_ARITY = {"neq": 3, "eq": 3, "has_attr": 4}
_TWO_ARG_TEMPLATES = {
    "connect_to": "connect {0} to {1}",
    "move_to": "move {0} to {1}",
    "pour_into": "pour {0} into {1}",
    "use_on": "use {0} on {1}",
}


class FrameSchema:
    """Minsky-style declarative frame with typed variable slots, defaults, relational constraints, preconditions, and effects."""

    def __init__(self, name, slots, defaults=None, constraints=None, preconditions=None, effects=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("schema name must be non-empty str")
        if not isinstance(slots, dict) or not slots:
            raise ValueError("slots must be non-empty dict {slot_name: expected_type}")
        self.name = name.strip()
        self.slots = {str(k): str(v) for k, v in slots.items()}
        self.defaults = dict(defaults or {})
        parsed_cons = []
        for c in (constraints or ()):
            tc = tuple(c)
            if not tc or str(tc[0]) not in _VALID_CONSTRAINT_ARITY or len(tc) != _VALID_CONSTRAINT_ARITY[str(tc[0])]:
                raise ValueError(f"invalid constraint specification: {tc!r}")
            parsed_cons.append(tc)
        self.constraints = parsed_cons
        self.preconditions = [tuple(p) for p in (preconditions or ())]
        self.effects = dict(effects or {})

    def bind(self, obs_bindings, entity_types=None, entity_attrs=None, state_facts=None):
        """Unify observations against typed slots, fill defaults, and validate types, constraints, and preconditions."""
        if not isinstance(obs_bindings, dict):
            raise ValueError("obs_bindings must be a dict")
        has_types = entity_types is not None
        etypes = {str(k): str(v) for k, v in (entity_types or {}).items()}
        eattrs = entity_attrs if isinstance(entity_attrs, dict) else {}
        sfacts = state_facts if isinstance(state_facts, dict) else {}
        bindings = {}
        missing = []
        violations = []

        for slot, req_type in self.slots.items():
            if slot in obs_bindings and obs_bindings[slot] is not None:
                val = obs_bindings[slot]
            elif slot in self.defaults:
                val = self.defaults[slot]
            else:
                missing.append(slot)
                continue
            bindings[slot] = val
            if req_type and req_type != "any" and has_types:
                if str(val) not in etypes:
                    violations.append(f"unknown_type:{slot}={val}")
                elif etypes[str(val)] != req_type:
                    violations.append(f"type_mismatch:{slot}={val}({etypes[str(val)]}!={req_type})")

        for con in self.constraints:
            op = str(con[0])
            if op == "neq":
                a, b = con[1], con[2]
                if a in bindings and b in bindings and bindings[a] == bindings[b]:
                    violations.append(f"constraint_neq:{a}=={b}=={bindings[a]}")
            elif op == "eq":
                a, b = con[1], con[2]
                if a in bindings and b in bindings and bindings[a] != bindings[b]:
                    violations.append(f"constraint_eq:{a}!={b}")
            elif op == "has_attr":
                slot, ak, av = con[1], con[2], con[3]
                if slot in bindings:
                    ent = str(bindings[slot])
                    raw_attrs = eattrs.get(ent)
                    attrs = raw_attrs if isinstance(raw_attrs, dict) else {}
                    if str(attrs.get(ak, "")).lower() != str(av).lower():
                        violations.append(f"constraint_attr:{ent}.{ak}!={av}")

        for pre in self.preconditions:
            if len(pre) == 2:
                pk, pv = str(pre[0]), str(pre[1])
                if str(sfacts.get(pk, "")) != pv:
                    violations.append(f"precondition_failed:{pk}!={pv}")
            elif len(pre) in (3, 4) and str(pre[0]) == "has_state":
                slot_k, fk = pre[1], pre[2]
                fv = pre[3] if len(pre) == 4 else True
                ent = str(bindings.get(slot_k, slot_k))
                if str(sfacts.get(f"{ent}.{fk}", "")).lower() != str(fv).lower():
                    violations.append(f"precondition_failed:{ent}.{fk}!={fv}")

        return {
            "schema": self.name,
            "ok": (len(missing) == 0 and len(violations) == 0),
            "bindings": bindings,
            "missing_slots": missing,
            "violations": violations,
        }

    def export_state(self):
        return {
            "name": self.name,
            "slots": dict(self.slots),
            "defaults": dict(self.defaults),
            "constraints": [list(c) for c in self.constraints],
            "preconditions": [list(p) for p in self.preconditions],
            "effects": dict(self.effects),
        }

    @classmethod
    def from_state(cls, data):
        return cls(
            name=data["name"],
            slots=data["slots"],
            defaults=data.get("defaults"),
            constraints=data.get("constraints"),
            preconditions=data.get("preconditions"),
            effects=data.get("effects"),
        )


class SchemaLibrary:
    """Registry of declarative `FrameSchema` definitions supporting matching and symbolic pre-effect chaining."""

    def __init__(self):
        self._schemas = {}

    def register(self, schema):
        if not isinstance(schema, FrameSchema):
            raise ValueError("schema must be FrameSchema instance")
        self._schemas[schema.name] = schema

    def match(self, obs_bindings, entity_types=None, entity_attrs=None, state_facts=None):
        """Return all registered schemas evaluated against `obs_bindings`, valid matches first."""
        results = [
            s.bind(obs_bindings, entity_types=entity_types, entity_attrs=entity_attrs, state_facts=state_facts)
            for s in self._schemas.values()
        ]
        results.sort(key=lambda r: (0 if r["ok"] else 1, len(r["violations"]), len(r["missing_slots"]), r["schema"]))
        return results

    def export_state(self):
        return {k: v.export_state() for k, v in self._schemas.items()}

    def load_state(self, data):
        if not isinstance(data, dict):
            return
        self._schemas = {str(k): FrameSchema.from_state(v) for k, v in data.items()}


class ProceduralSchema:
    """Variable-parameterized lifted multi-step macro option (`?arg0, ?arg1 -> concrete primitive sequence`)."""

    def __init__(self, name, params, preconditions, steps, effects, support=1, successes=1):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("procedure name must be non-empty str")
        self.name = name.strip()
        self.params = [str(p) for p in (params or ())]
        self.preconditions = dict(preconditions or {})
        self.steps = [
            {
                "verb": str(s["verb"]),
                "args": [str(a) for a in s.get("args", ())],
                **({"template": str(s["template"])} if s.get("template") else {}),
            }
            for s in (steps or ())
        ]
        self.effects = dict(effects or {})
        self.support = int(support)
        self.successes = int(successes)

    def instantiate(self, bindings):
        """Ground all `?param` placeholders across steps while enforcing parameter preconditions."""
        if not isinstance(bindings, dict):
            raise ValueError("bindings must be a dict")
        missing = [p for p in self.params if p not in bindings]
        if missing:
            raise ValueError(f"missing procedure parameter bindings: {missing}")
        min_ents = int(self.preconditions.get("min_entities", 0))
        if min_ents > 0 and self.params:
            distinct_vals = {str(bindings[p]) for p in self.params}
            if len(distinct_vals) < min_ents:
                raise ValueError(f"precondition min_entities={min_ents} violated: got {len(distinct_vals)} distinct bindings")
        out = []
        for st in self.steps:
            grounded_args = [str(bindings.get(a, a)) for a in st["args"]]
            if st.get("template") and len(grounded_args) >= 2:
                out.append(st["template"].format(*grounded_args))
            else:
                out.append(" ".join([st["verb"]] + grounded_args).strip())
        return out

    def export_state(self):
        return {
            "name": self.name,
            "params": list(self.params),
            "preconditions": dict(self.preconditions),
            "steps": [
                {"verb": s["verb"], "args": list(s["args"]), **({"template": s["template"]} if s.get("template") else {})}
                for s in self.steps
            ],
            "effects": dict(self.effects),
            "support": self.support,
            "successes": self.successes,
        }

    @classmethod
    def from_state(cls, data):
        return cls(
            name=data["name"],
            params=data.get("params"),
            preconditions=data.get("preconditions"),
            steps=data.get("steps"),
            effects=data.get("effects"),
            support=data.get("support", 1),
            successes=data.get("successes", 1),
        )


class ProcedureInducer:
    """Induce alpha-renamed variable-parameterized `ProceduralSchema` macros from successful episode traces."""

    def __init__(self, min_support=2):
        if isinstance(min_support, bool) or int(min_support) < 1:
            raise ValueError("min_support must be integer >= 1")
        self.min_support = int(min_support)

    @staticmethod
    def _alpha_lift(actions):
        """Parse relational commands and lift role arguments consistently into canonical `?x0, ?x1, ...`."""
        arg_to_var = {}
        params = []
        lifted_steps = []
        for act in actions:
            raw = str(act).strip()
            if not raw:
                continue
            verb, roles = parse_relational_action(raw)
            ports = parse_connect_ports(raw) if verb == "connect_to" else None
            tmpl = None
            if ports is not None:
                (oa, pa), (ob, pb) = ports
                role_args = [oa, ob]
                left = " ".join(p for p in ("{0}", pa) if p)
                right = " ".join(p for p in ("{1}", pb) if p)
                tmpl = f"connect {left} to {right}"
            else:
                role_args = []
                if roles.get("primary"):
                    role_args.append(roles["primary"])
                if roles.get("secondary"):
                    role_args.append(roles["secondary"])
                if verb in _TWO_ARG_TEMPLATES and len(role_args) == 2:
                    tmpl = _TWO_ARG_TEMPLATES[verb]
            step_args = []
            for r_arg in role_args:
                key = str(r_arg).strip().lower()
                if key not in arg_to_var:
                    vname = f"?x{len(params)}"
                    arg_to_var[key] = vname
                    params.append(vname)
                step_args.append(arg_to_var[key])
            st_rec = {"verb": verb, "args": step_args}
            if tmpl and len(step_args) == 2:
                st_rec["template"] = tmpl
            lifted_steps.append(st_rec)
        return params, lifted_steps

    def induce(self, episode_traces):
        """Cluster episodes by alpha-lifted action structure and synthesize non-colliding `ProceduralSchema` macros."""
        buckets = defaultdict(list)
        for ep in (episode_traces or []):
            if not isinstance(ep, dict):
                continue
            raw_actions = ep.get("action_seq")
            if raw_actions is None:
                raw_actions = [st["action"] for st in ep.get("steps", []) if isinstance(st, dict) and "action" in st]
            clean_actions = [str(a).strip() for a in (raw_actions or []) if str(a).strip()]
            if len(clean_actions) < 2:
                continue
            params, lifted_steps = self._alpha_lift(clean_actions)
            if len(lifted_steps) < 2:
                continue
            sig = tuple((s["verb"], tuple(s["args"]), s.get("template", "")) for s in lifted_steps)
            buckets[sig].append((params, lifted_steps, bool(ep.get("solved", False)), str(ep.get("outcome", "ok"))))

        schemas = []
        for sig in sorted(buckets.keys()):
            items = buckets[sig]
            support = len(items)
            succ_items = [it for it in items if it[2]]
            successes = len(succ_items)
            if support < self.min_support or successes == 0:
                continue
            params, lifted_steps, _, last_out = succ_items[-1]
            name = "->".join(
                f"{s['verb']}({','.join(s['args'])})" if s["args"] else s["verb"]
                for s in lifted_steps
            )
            schemas.append(ProceduralSchema(
                name=name,
                params=params,
                preconditions={"min_entities": len(params)},
                steps=lifted_steps,
                effects={"terminal_outcome": last_out},
                support=support,
                successes=successes,
            ))
        return schemas
