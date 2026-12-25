"""Relational text-action parsing and goal-role lifting. Contract: contracts/epistemic/text_grounding.md"""

import collections
import math
import re
from collections import defaultdict

_RAW_STOPWORDS = frozenset(
    "a an the on in at of to by for with from as is are was were be been and or "
    "you see called this that it its into around there".split()
)
_RAW_WORD_RE = re.compile(r"[a-z0-9_]+")

_TWO_ARG_PATTERNS = (
    ("connect_to", re.compile(r"^connect\s+(.+?)\s+to\s+(.+)$", re.IGNORECASE)),
    ("move_to", re.compile(r"^move\s+(.+?)\s+to\s+(.+)$", re.IGNORECASE)),
    ("pour_into", re.compile(r"^pour\s+(.+?)\s+into\s+(.+)$", re.IGNORECASE)),
    ("use_on", re.compile(r"^use\s+(.+?)\s+on\s+(.+)$", re.IGNORECASE)),
)
_ONE_ARG_PREFIXES = (
    ("focus_on", "focus on "),
    ("look_at", "look at "),
    ("pick_up", "pick up "),
    ("put_down", "put down "),
    ("go_to", "go to "),
    ("open", "open "),
    ("close", "close "),
    ("activate", "activate "),
    ("deactivate", "deactivate "),
    ("disconnect", "disconnect "),
    ("mix", "mix "),
    ("eat", "eat "),
)
_APPARATUS_WORDS = ("battery", "wire", "bulb", "switch", "voltmeter", "ammeter", "thermometer", "circuit")
_SINGLE_SUFFIX_RE = re.compile(r"\s+[a-z0-9]$", re.IGNORECASE)


def _names_match(goal_term, action_obj):
    """Match normalized entity names including suffix-stripped valid_actions forms."""
    g = str(goal_term).strip().lower()
    a = str(action_obj).strip().lower()
    if not g or not a:
        return False
    if g == a or g in a:
        return True
    g_stem = _SINGLE_SUFFIX_RE.sub("", g).strip()
    return bool(g_stem and len(g_stem) >= 4 and (a == g_stem or g_stem in a))


def parse_relational_action(action):
    """Parse English relational commands into `(verb_schema, role_objects)`."""
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a non-empty string")
    text = action.strip()
    lower = text.lower()
    for schema, pat in _TWO_ARG_PATTERNS:
        m = pat.match(text)
        if m:
            return schema, {"primary": m.group(1).strip().lower(), "secondary": m.group(2).strip().lower()}
    for schema, prefix in _ONE_ARG_PREFIXES:
        if lower.startswith(prefix):
            return schema, {"primary": text[len(prefix):].strip().lower()}
    tokens = text.split()
    if len(tokens) == 1:
        return tokens[0].lower(), {}
    if len(tokens) == 2:
        return tokens[0].lower(), {"primary": tokens[1].lower()}
    return tokens[0].lower(), {"primary": tokens[1].lower(), "secondary": " ".join(tokens[2:]).lower()}


def _classify_object(obj_name, entities):
    if not obj_name:
        return "NONE"
    goal = entities.get("goal", {})
    targets = [str(t).lower() for t in goal.get("targets", ())]
    goal_rooms = [str(r).lower() for r in goal.get("rooms", ())]
    boxes = [str(b).lower() for b in goal.get("boxes", ())]
    room_state = entities.get("room_state", {})
    closed_doors = [str(d).lower() for d in room_state.get("closed_doors", ())]

    if any(_names_match(t, obj_name) for t in targets):
        return "GOAL_TARGET"
    if any(_names_match(b, obj_name) for b in boxes):
        return "GOAL_BOX"
    if any(_names_match(r, obj_name) for r in goal_rooms) and "door" not in obj_name:
        return "GOAL_ROOM"
    if "door" in obj_name:
        if any(r in obj_name for r in goal_rooms):
            return "GOAL_DOOR"
        if any(d in obj_name for d in closed_doors) or obj_name == "door":
            return "CLOSED_DOOR"
        return "DOOR"
    if any(w in obj_name for w in _APPARATUS_WORDS):
        return "TEST_APPARATUS"
    return "DISTRACTOR"


def lift_action_roles(observation, action):
    """Lift concrete text command into `(verb_schema, lifted_role_features)`."""
    entities = getattr(observation, "entities", None)
    if entities is None and isinstance(observation, dict):
        entities = observation.get("entities", {})
    if not isinstance(entities, dict):
        raise ValueError("observation must expose entities")

    verb_schema, roles = parse_relational_action(action)
    primary = roles.get("primary", "")
    secondary = roles.get("secondary", "")

    agent = entities.get("agent", {})
    goal = entities.get("goal", {})
    room_state = entities.get("room_state", {})
    cur_room = str(agent.get("room", "")).lower()
    goal_rooms = [str(r).lower() for r in goal.get("rooms", ())]
    targets = [str(t).lower() for t in goal.get("targets", ())]
    visible = [str(v).lower() for v in room_state.get("visible", ())]
    inventory = [str(i).lower() for i in agent.get("inventory", ())]

    target_visible = any(any(_names_match(t, v) for t in targets) for v in visible) or any(
        any(_names_match(t, i) for t in targets) for i in inventory
    )
    in_goal_room = any(r == cur_room or r in cur_room for r in goal_rooms)

    lifted = {
        "role.primary": _classify_object(primary, entities),
        "role.secondary": _classify_object(secondary, entities),
        "role.in_goal_room": str(in_goal_room),
        "role.target_visible": str(target_visible),
    }
    return verb_schema, lifted


_PORT_IN_RE = re.compile(r"^(anode|cathode|terminal\s+\d+)\s+in\s+(.+)$", re.IGNORECASE)
_PORT_SUFFIX_RE = re.compile(r"^(.+?)\s+(anode|cathode|terminal\s+\d+)$", re.IGNORECASE)


def _split_port(endpoint):
    text = str(endpoint).strip().lower()
    m1 = _PORT_IN_RE.match(text)
    if m1:
        return m1.group(2).strip(), m1.group(1).strip()
    m2 = _PORT_SUFFIX_RE.match(text)
    if m2:
        return m2.group(1).strip(), m2.group(2).strip()
    return text, ""


def parse_connect_ports(action):
    """Parse `connect A to B` into `((obj_a, port_a), (obj_b, port_b))`, else None."""
    schema, roles = parse_relational_action(action)
    if schema != "connect_to":
        return None
    return _split_port(roles.get("primary", "")), _split_port(roles.get("secondary", ""))


def classify_port_components(observation):
    """Syntactically discover SOURCE, DETECTOR, BRIDGE, and TARGET port objects from legal connect actions."""
    entities = getattr(observation, "entities", None)
    if entities is None and isinstance(observation, dict):
        entities = observation.get("entities", {})
    legal = getattr(observation, "legal_actions", None)
    if legal is None and isinstance(observation, dict):
        legal = observation.get("legal_actions", ())
    if not isinstance(entities, dict) or not legal:
        return {"sources": [], "detectors": [], "bridges": [], "targets": [], "cmd_index": {}}

    targets = [str(t).lower() for t in entities.get("goal", {}).get("targets", ())]
    visible = [str(v).lower() for v in entities.get("room_state", {}).get("visible", ())]
    ports_by_obj = defaultdict(set)
    cmd_index = {}

    for act in legal:
        parsed = parse_connect_ports(act)
        if parsed is None:
            continue
        (oa, pa), (ob, pb) = parsed
        if oa == ob:
            continue
        if pa:
            ports_by_obj[oa].add(pa)
        elif any(_names_match(t, oa) for t in targets):
            ports_by_obj[oa].add("")
        if pb:
            ports_by_obj[ob].add(pb)
        elif any(_names_match(t, ob) for t in targets):
            ports_by_obj[ob].add("")
        cmd_index[((oa, pa), (ob, pb))] = act

    sources, detectors, bridges, target_objs = [], [], [], []
    vis_joined = "\n".join(visible)
    for obj, pset in sorted(ports_by_obj.items()):
        if any(_names_match(t, obj) for t in targets):
            target_objs.append(obj)
            continue
        if visible and obj not in vis_joined:
            continue
        if {"anode", "cathode"} <= pset:
            pat = re.compile(
                rf"\b{re.escape(obj)}(?:\s*\(|\s*,\s*which\s+is|\s+is|\s+turned)?\s+(?:which\s+is\s+)?(?:on|off|activated|deactivated)\b",
                re.IGNORECASE,
            )
            if any(pat.search(vis) for vis in visible):
                detectors.append(obj)
            else:
                sources.append(obj)
        elif {"terminal 1", "terminal 2"} <= pset:
            bridges.append(obj)

    detectors = [d for d in detectors if "in room" not in d] or detectors
    return {
        "sources": sources,
        "detectors": detectors,
        "bridges": bridges,
        "targets": target_objs,
        "cmd_index": cmd_index,
    }


_RAW_KV_RE = re.compile(r"\b([a-z][a-z0-9_]*)=([a-z0-9_.-]+)\b")


class ContrastiveTextGrounder:
    """Unsupervised multi-entity predicate-slot induction from raw transition texts (zero domain lexicon)."""

    def __init__(self):
        self._init_history = []
        self._verb_history = defaultdict(list)
        self._slot_values = defaultdict(set)
        self._arg_slots = set()
        self._entity_key = "workspace"
        self._entity_slots = {"workspace": {}}
        self._multi_entity = False

    def start_episode(self, init_text, legal_actions=()):
        """Initialize per-entity slot state from initial raw text and legal command signatures."""
        arg_verbs = defaultdict(set)
        arg_counts = defaultdict(int)
        verbs = []
        for act in legal_actions:
            parts = str(act).split()
            if parts:
                v = parts[0].lower()
                if v not in verbs:
                    verbs.append(v)
            if len(parts) >= 2:
                tok = parts[1].lower()
                arg_counts[tok] += 1
                if parts[0]:
                    arg_verbs[tok].add(parts[0].lower())
        multi_entities = sorted(tok for tok, vset in arg_verbs.items() if len(vset) >= 2)
        self._multi_entity = len(multi_entities) >= 2
        init_toks = _RAW_WORD_RE.findall(str(init_text).lower())
        if multi_entities:
            init_matches = [t for t in init_toks if t in arg_verbs and len(arg_verbs[t]) >= 2]
            self._entity_key = init_matches[0] if init_matches else max(multi_entities, key=lambda t: arg_counts[t])
            entity_list = multi_entities
        else:
            self._entity_key = "workspace"
            entity_list = ["workspace"]

        toks = [t for t in init_toks if t not in _RAW_STOPWORDS and t not in entity_list and t not in arg_verbs]
        self._init_history.append(toks)
        if len(self._init_history) > 64:
            del self._init_history[0]
        if len(self._init_history) >= 2:
            common = set(self._init_history[0])
            for h in self._init_history[1:]:
                common &= set(h)
            varying = [t for t in toks if t not in common]
            init_sig = varying[0] if varying else (toks[-1] if toks else "init")
        else:
            init_sig = toks[-1] if toks else "init"
        self._entity_slots = {}
        for ent in entity_list:
            slots = {"init_sig": init_sig}
            for v in verbs:
                slots[f"slot_{v}"] = "unrun"
            self._entity_slots[ent] = slots
        return self.entities()

    def target_entity(self):
        """Return primary inferred goal entity id when multiple entities exist."""
        return self._entity_key if self._multi_entity else None

    def observe_transition(self, action, next_text, prev_legal=None, next_legal=None):
        """Update induced `slot.<verb>` (and structural `k=v`) predicates cleanly per target entity."""
        parts = str(action).split()
        verb = parts[0].lower() if parts else "noop"
        tgt = parts[1].lower() if len(parts) >= 2 and parts[1].lower() in self._entity_slots else self._entity_key
        slots = self._entity_slots.setdefault(tgt, {})
        slot_name = f"slot_{verb}"
        prev_val = slots.get(slot_name, "unrun")
        v_root = verb.rstrip("e")
        low_text = str(next_text).lower()
        kv_pairs = [(k, v) for k, v in _RAW_KV_RE.findall(low_text) if k not in _RAW_STOPWORDS]
        for k, v in kv_pairs:
            slots[f"kv_{k}"] = v
        if kv_pairs:
            val = "observed"
        else:
            raw_toks = [
                t
                for t in _RAW_WORD_RE.findall(low_text)
                if t not in _RAW_STOPWORDS
                and t not in self._entity_slots
                and t != verb
                and not (len(v_root) >= 4 and t.startswith(v_root))
            ]
            hist_key = f"{self._entity_key}:{verb}"
            hist = self._verb_history[hist_key]
            hist.append(raw_toks)
            if len(hist) > 64:
                del hist[0]
            if len(hist) >= 3:
                df = collections.Counter()
                for row_h in hist:
                    df.update(set(row_h))
                bp_thresh = max(2, math.ceil(0.85 * len(hist)))
                boilerplate = {tok for tok, cnt in df.items() if cnt >= bp_thresh}
                varying = [t for t in raw_toks if t not in boilerplate]
                if varying:
                    max_df = max(df[t] for t in varying)
                    if max_df >= 2:
                        val = next(t for t in varying if df[t] == max_df)
                    else:
                        val = varying[0]
                else:
                    val = raw_toks[-1] if raw_toks else "done"
            elif len(hist) == 2:
                common = set(hist[0]) & set(hist[1])
                varying = [t for t in raw_toks if t not in common]
                val = varying[0] if varying else (raw_toks[-1] if raw_toks else "done")
            else:
                val = raw_toks[-1] if raw_toks else "done"
        slots[slot_name] = val
        slot_scope_key = f"{self._entity_key}:{slot_name}"
        if val not in ("unrun", "unmeasured"):
            self._slot_values[slot_scope_key].add(val)

        # Invalidate stale multi-outcome diagnostic slots when an arg-parameterized operator mutates workspace state.
        is_param_op = len(parts) >= 2 and parts[1].lower() not in self._entity_slots
        if is_param_op:
            self._arg_slots.add(slot_scope_key)
        legal_reverted = (
            prev_legal is not None
            and next_legal is not None
            and bool(self._arg_slots)
            and len(tuple(next_legal)) < len(tuple(prev_legal))
            and not parts[1:]
        )
        arg_changed = is_param_op and prev_val not in ("unrun", val)
        if arg_changed or legal_reverted:
            for sk, sv in list(slots.items()):
                sk_scoped = f"{self._entity_key}:{sk}"
                if (
                    sk != slot_name
                    and sk.startswith("slot_")
                    and sk_scoped not in self._arg_slots
                    and sv != "unrun"
                    and len(self._slot_values.get(sk_scoped, ())) >= 2
                ):
                    slots[sk] = "unrun"
        return self.entities()

    def entities(self):
        """Return structured per-entity slot map built solely from induced text slots."""
        return {ent: dict(slots) for ent, slots in self._entity_slots.items()}

    def export_state(self):
        """Serialize learned initial-context vocabulary, observed multi-outcome slots, and active entity slots."""
        return {
            "init_history": [list(row) for row in self._init_history],
            "slot_values": {str(k): sorted(str(v) for v in vs) for k, vs in self._slot_values.items()},
            "arg_slots": sorted(self._arg_slots),
            "entity_key": self._entity_key,
            "multi_entity": self._multi_entity,
            "entity_slots": {str(ent): {str(k): str(v) for k, v in slots.items()} for ent, slots in self._entity_slots.items()},
        }

    def load_state(self, data):
        """Restore active entity slots (keeping contrastive histories stationary per episode)."""
        if not isinstance(data, dict):
            return
        self._init_history = []
        self._verb_history = defaultdict(list)
        raw_sv = data.get("slot_values")
        self._slot_values = defaultdict(set)
        if isinstance(raw_sv, dict):
            for k, vs in raw_sv.items():
                if isinstance(vs, (list, tuple, set)):
                    self._slot_values[str(k)] = {str(v) for v in vs}
        raw_as = data.get("arg_slots")
        self._arg_slots = {str(s) for s in raw_as} if isinstance(raw_as, (list, tuple, set)) else set()
        self._entity_key = str(data.get("entity_key", "workspace"))
        self._multi_entity = bool(data.get("multi_entity", False))
        raw_slots = data.get("entity_slots")
        if isinstance(raw_slots, dict) and raw_slots:
            self._entity_slots = {
                str(ent): {str(k): str(val) for k, val in (slots or {}).items()}
                for ent, slots in raw_slots.items()
            }
        else:
            self._entity_slots = {"workspace": {}}


_MOVE_TO_RE = re.compile(r"you move (?:through the door )?to the ([^.\n]+)\.", re.IGNORECASE)
_FOCUS_MSG_RE = re.compile(r"you focus on (?:the )?([^.\n]+)\.", re.IGNORECASE)


def _edge_for_connect_action(action, sw_belief):
    """Map an executed `connect X to Y` command onto its canonical apparatus edge if applicable."""
    schema, roles = parse_relational_action(action)
    if schema != "connect_to":
        return None
    p = roles.get("primary", "")
    s = roles.get("secondary", "")

    def _node(expr):
        if "anode in battery" in expr:
            return "anode"
        if "battery cathode" in expr:
            return "cathode"
        app = sw_belief.get("apparatus", {})
        for w in app.get("wires", ()):
            if expr.startswith(w + " ") or expr == w:
                return w
        b = app.get("bulb", "")
        if b and b in expr:
            return b
        return expr

    return tuple(sorted((_node(p), _node(s))))


def _init_sw_belief(obs):
    """Initialize structured ScienceWorld room/apparatus belief state from initial observation."""
    agent_room = str(obs.entities.get("agent", {}).get("room", "unknown_room")).lower()
    room_graph = defaultdict(dict)
    scanned = set()
    visited = set()
    if agent_room != "unknown_room":
        scanned.add(agent_room)
        visited.add(agent_room)
        rs = obs.entities.get("room_state", {})
        for d in rs.get("closed_doors", ()):
            room_graph[agent_room][str(d).lower()] = "closed"
        for d in rs.get("open_doors", ()):
            room_graph[agent_room][str(d).lower()] = "open"
    return {
        "current_room": agent_room,
        "visited_rooms": visited,
        "scanned_rooms": scanned,
        "room_graph": room_graph,
        "focused": False,
        "focused_object": None,
        "picked_up_focused": False,
        "connections": set(),
        "circuit_checked": False,
        "bulb_on": None,
        "apparatus": {},
        "port_edges": [],
        "port_used": set(),
        "waited_after_wire": False,
        "checked_detector": False,
        "detector_on": None,
        "detector_obj": None,
        "tried_detectors": set(),
        "control_passed": False,
        "bypass_mode": False,
        "cached_ports": None,
    }


def _update_sw_belief(sw_belief, action, step_res, prev_obs, next_obs):
    """Update structured ScienceWorld room/apparatus belief state after an action."""
    msg = step_res.observation.text.lower()
    prev_room = sw_belief["current_room"]
    parsed_room = str(next_obs.entities.get("agent", {}).get("room", "unknown_room")).lower()
    move_match = _MOVE_TO_RE.search(msg)
    if parsed_room != "unknown_room":
        sw_belief["current_room"] = parsed_room
        sw_belief["visited_rooms"].add(parsed_room)
        sw_belief["scanned_rooms"].add(parsed_room)
        rs = next_obs.entities.get("room_state", {})
        for d in rs.get("closed_doors", ()):
            sw_belief["room_graph"][parsed_room][str(d).lower()] = "closed"
        for d in rs.get("open_doors", ()):
            dest = str(d).lower()
            sw_belief["room_graph"][parsed_room][dest] = "open"
    elif move_match:
        new_room = move_match.group(1).strip().lower()
        if prev_room and prev_room != "unknown_room":
            sw_belief["room_graph"][prev_room][new_room] = "open"
            sw_belief["room_graph"][new_room][prev_room] = "open"
        sw_belief["current_room"] = new_room
        sw_belief["visited_rooms"].add(new_room)

    if action.strip().lower() in ("look around", "look"):
        if sw_belief["current_room"] and sw_belief["current_room"] != "unknown_room":
            sw_belief["scanned_rooms"].add(sw_belief["current_room"])

    cur_room = sw_belief["current_room"]
    if ("the door is now open" in msg or "already open" in msg) and action.lower().startswith("open "):
        alow = action.lower().strip()
        if alow.startswith("open door to "):
            dest = alow[len("open door to "):].strip()
        elif alow.endswith(" door"):
            dest = alow[len("open "):-len(" door")].strip()
        else:
            dest = ""
        if dest and cur_room != "unknown_room":
            sw_belief["room_graph"][cur_room][dest] = "open"

    if action.strip().lower() in ("look around", "look") or next_obs.entities.get("room_state", {}).get("visible"):
        comp = classify_port_components(next_obs)
        if comp["sources"] and comp["detectors"] and len(comp["bridges"]) >= 3:
            sw_belief["cached_ports"] = (
                tuple(comp["sources"]),
                tuple(comp["detectors"]),
                tuple(comp["bridges"]),
                tuple(comp["targets"]),
            )
    if "you focus on " in msg:
        sw_belief["focused"] = True
        fm = _FOCUS_MSG_RE.search(msg)
        if fm:
            sw_belief["focused_object"] = fm.group(1).strip().lower()
    if action.lower().startswith("pick up ") and ("to the inventory" in msg or "already in inventory" in msg):
        if sw_belief.get("focused"):
            sw_belief["picked_up_focused"] = True
    app = sw_belief.get("apparatus", {})
    if action == "wait1":
        sw_belief["waited_after_wire"] = True
        if app:
            if not sw_belief.get("circuit_checked"):
                app["waited"] = True
            elif app.get("ctrl_stage") == 3:
                app["ctrl_stage"] = 4
    if action.startswith("disconnect "):
        disc_obj = action[len("disconnect "):].strip().lower()
        sw_belief["port_edges"] = [
            e for e in sw_belief.get("port_edges", []) if e[0][0] != disc_obj and e[1][0] != disc_obj
        ]
        sw_belief["port_used"] = {
            pt for e in sw_belief["port_edges"] for pt in e
        }
        sw_belief["waited_after_wire"] = False
        if disc_obj == sw_belief.get("detector_obj"):
            sw_belief["tried_detectors"].add(disc_obj)
            sw_belief["detector_obj"] = None
            sw_belief["checked_detector"] = False
            sw_belief["detector_on"] = None
            sw_belief["bypass_mode"] = False
            sw_belief["control_passed"] = False
        elif sw_belief.get("checked_detector") and sw_belief.get("detector_on") is False:
            sw_belief["bypass_mode"] = True
    if action.startswith("disconnect ") and sw_belief.get("circuit_checked"):
        if app.get("ctrl_stage", 0) == 0:
            app["ctrl_stage"] = 1
        elif app.get("ctrl_stage") == 1:
            app["ctrl_stage"] = 2
        elif app.get("ctrl_stage", 0) >= 5:
            bulbs = sorted(
                a[len("look at "):].strip()
                for a in next_obs.legal_actions
                if a.lower().startswith("look at ")
                and "light bulb" in a.lower()
                and "anode" not in a.lower()
                and "cathode" not in a.lower()
            )
            preferred = [b for b in bulbs if "in room" not in b] or bulbs
            if preferred:
                nxt_idx = app.get("bulb_idx", 0) + 1
                app["bulb_idx"] = nxt_idx
                app["bulb"] = preferred[nxt_idx % len(preferred)]
                app["stage"] = 0
                app["waited"] = False
                app["ctrl_stage"] = 0
                sw_belief["circuit_checked"] = False
                sw_belief["bulb_on"] = None
    if "is now connected to" in msg:
        parsed_conn = parse_connect_ports(action)
        if parsed_conn is not None:
            (oa, pa), (ob, pb) = parsed_conn
            sw_belief["port_edges"].append(((oa, pa), (ob, pb)))
            sw_belief["port_used"].add((oa, pa))
            sw_belief["port_used"].add((ob, pb))
            sw_belief["waited_after_wire"] = False
        edge = _edge_for_connect_action(action, sw_belief)
        if edge is not None:
            sw_belief["connections"].add(edge)
        if action == sw_belief.get("pending_connect_cmd") and "stage" in app:
            app["stage"] += 1
            sw_belief["pending_connect_cmd"] = None
        elif action == sw_belief.get("pending_ctrl_cmd") and app.get("ctrl_stage") == 2:
            app["ctrl_stage"] = 3
            sw_belief["pending_ctrl_cmd"] = None
    if action.lower().startswith("look at ") and ("which is on" in msg or "which is off" in msg):
        det_name = action[len("look at "):].strip().lower()
        is_on = "which is on" in msg
        if not sw_belief.get("bypass_mode"):
            sw_belief["detector_obj"] = det_name
            sw_belief["detector_on"] = is_on
            sw_belief["checked_detector"] = True
        else:
            if is_on:
                sw_belief["control_passed"] = True
            else:
                sw_belief["tried_detectors"].add(det_name)
                sw_belief["detector_obj"] = det_name
    if action.lower().startswith("look at ") and "light bulb" in action.lower():
        app_bulb = app.get("bulb", "")
        if not app_bulb or app_bulb in action.lower():
            if not sw_belief.get("circuit_checked"):
                if "which is on" in msg:
                    sw_belief["bulb_on"] = True
                    sw_belief["circuit_checked"] = True
                elif "which is off" in msg:
                    sw_belief["bulb_on"] = False
                    sw_belief["circuit_checked"] = True
            elif app.get("ctrl_stage") == 4:
                if "which is on" in msg:
                    app["control_passed"] = True
                else:
                    app["ctrl_stage"] = 5


def _outcome_label(verb, step_res, prev_obs=None):
    """Classify an environment step outcome into a canonical outcome label."""
    if step_res.info.get("destroyed"):
        return "destroyed"
    if step_res.info.get("solved"):
        return "solved"
    if verb in ("submit", "ship"):
        return "wrong_submission"
    res_meta = getattr(step_res.observation, "metadata", None) or {}
    prev_prof = (
        res_meta.get("action_risk_profiles", {}).get(verb)
        or (
            (getattr(prev_obs, "metadata", None) or {}).get("action_risk_profiles", {}).get(verb)
            if prev_obs is not None and not isinstance(prev_obs, dict)
            else ((prev_obs.get("metadata") or {}).get("action_risk_profiles", {}).get(verb) if isinstance(prev_obs, dict) else None)
        )
    )
    if step_res.terminated and not step_res.info.get("solved"):
        if prev_prof == "terminal":
            return "wrong_submission"
        if step_res.external_score < 0:
            txt = step_res.observation.text.lower()
            if "goal" not in (prev_obs.entities if prev_obs else {}) and any(tok in txt for tok in ("fail", "wrong", "mismatch", "dispatched")):
                return "wrong_submission"
            return "terminal_failure"
    if verb == "purify":
        return "purified_ok"
    if verb == "run_smoke":
        smoke = step_res.observation.entities.get("workspace", {}).get("smoke_status")
        return f"smoke_{smoke}"
    if step_res.reward > 0:
        return "progress"
    if prev_obs is not None and "goal" in prev_obs.entities:
        prev_room = prev_obs.entities.get("agent", {}).get("room")
        next_room = step_res.observation.entities.get("agent", {}).get("room")
        prev_doors = prev_obs.entities.get("room_state", {}).get("closed_doors")
        next_doors = step_res.observation.entities.get("room_state", {}).get("closed_doors")
        prev_inv = prev_obs.entities.get("agent", {}).get("inventory")
        next_inv = step_res.observation.entities.get("agent", {}).get("inventory")
        if prev_room != next_room or prev_doors != next_doors or prev_inv != next_inv:
            return "state_changed"
    return f"{verb}_done"


def _bfs_next_room(room_graph, start, targets):
    """Return immediate neighbor room on shortest path from `start` to any room in `targets`."""
    if not start or start == "unknown_room" or not targets:
        return None
    target_set = {t.lower() for t in targets}
    if start in target_set:
        return None
    queue = collections.deque([(start, None)])
    seen = {start}
    while queue:
        room, first_hop = queue.popleft()
        neighbors = sorted(room_graph.get(room, {}).keys())
        for nxt in neighbors:
            hop = nxt if first_hop is None else first_hop
            if nxt in target_set or any(t in nxt for t in target_set):
                return hop
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, hop))
    return None


class PragmaticDialogueGrounder:
    """Phase 16 pragmatic speech-act classifier, anaphora resolver, and ambiguity/clarification detector."""

    def __init__(self, max_history=20):
        self.max_history = max(1, int(max_history))
        self._entity_stack = []

    def observe_entities(self, entities):
        """Push active entity IDs onto the dialogue salience stack."""
        for ent in entities or ():
            s = str(ent).strip()
            if s:
                if s in self._entity_stack:
                    self._entity_stack.remove(s)
                self._entity_stack.append(s)
        if len(self._entity_stack) > self.max_history:
            self._entity_stack = self._entity_stack[-self.max_history:]

    def ground_utterance(self, utterance, context_entities=()):
        """Classify speech act, resolve anaphora ('it'/'that'), and emit clarification if ambiguous."""
        text = str(utterance or "").strip()
        if not text:
            raise ValueError("utterance must be non-empty")
        if context_entities:
            self.observe_entities(context_entities)
        low = text.lower()
        toks = [w.strip(".,!?:;\"'()") for w in low.split() if w.strip(".,!?:;\"'()")]

        # 1. Speech-act classification
        if low.endswith("?") or (toks and toks[0] in {"what", "which", "where", "why", "how", "is", "are", "does"}):
            act = "clarify"
        elif any(w in toks for w in ("no", "reject", "stop", "cancel", "false", "wrong", "never")):
            act = "reject"
        elif any(w in toks for w in ("commit", "submit", "confirm", "execute", "finalize")):
            act = "commit"
        elif any(w in toks for w in ("please", "heat", "inspect", "purify", "open", "run", "move", "check")):
            act = "request"
        else:
            act = "inform"

        # 2. Explicit entity match + anaphora resolution + ambiguity check
        pool = list(context_entities) if context_entities else list(self._entity_stack)
        explicit = [e for e in pool if str(e).lower() in low]
        if explicit:
            resolved = explicit[0]
            ambiguous = len(explicit) > 1
        elif any(p in toks for p in ("it", "that", "this", "same")) and self._entity_stack:
            resolved = self._entity_stack[-1]
            ambiguous = False
        elif len(pool) > 1 and act in {"request", "commit"}:
            # Underspecified imperative when multiple candidate entities share the category token
            resolved = None
            ambiguous = True
        elif len(pool) == 1:
            resolved = pool[0]
            ambiguous = False
        else:
            resolved = None
            ambiguous = False

        clarification = f"Clarify target entity among {', '.join(str(x) for x in pool[:4])}?" if ambiguous else None
        return {
            "speech_act": act,
            "resolved_entity": resolved,
            "ambiguous": ambiguous,
            "clarification_query": clarification,
        }
