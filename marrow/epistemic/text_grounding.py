"""Relational text-action parsing and goal-role lifting. Contract: contracts/epistemic/text_grounding.md"""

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


class ContrastiveTextGrounder:
    """Unsupervised incremental predicate-slot induction from raw transition texts (zero domain lexicon)."""

    def __init__(self):
        self._verb_history = defaultdict(list)
        self._entity_key = "workspace"
        self._slots = {}

    def start_episode(self, init_text, legal_actions=()):
        """Initialize episode slot state from initial raw text and legal command verbs."""
        self._slots = {}
        arg_counts = defaultdict(int)
        verbs = []
        for act in legal_actions:
            parts = str(act).split()
            if parts:
                v = parts[0].lower()
                if v not in verbs:
                    verbs.append(v)
            if len(parts) >= 2:
                arg_counts[parts[1].lower()] += 1
        self._entity_key = max(arg_counts, key=arg_counts.get) if arg_counts else "workspace"
        toks = [t for t in _RAW_WORD_RE.findall(str(init_text).lower()) if t not in _RAW_STOPWORDS and t != self._entity_key]
        self._slots["init_sig"] = toks[-1] if toks else "init"
        for v in verbs:
            self._slots[f"slot_{v}"] = "unrun"
        return self.entities()

    def observe_transition(self, action, next_text):
        """Update induced `slot.<verb>` predicates via contrastive terminal outcome token extraction."""
        verb = str(action).split()[0].lower() if str(action).strip() else "noop"
        v_root = verb.rstrip("e")
        raw_toks = [
            t
            for t in _RAW_WORD_RE.findall(str(next_text).lower())
            if t not in _RAW_STOPWORDS
            and t != self._entity_key
            and t != verb
            and not (len(v_root) >= 4 and t.startswith(v_root))
        ]
        hist = self._verb_history[verb]
        hist.append(raw_toks)
        if len(hist) > 64:
            del hist[0]
        if len(hist) >= 2:
            common = set(hist[0])
            for h in hist[1:]:
                common &= set(h)
            varying = [t for t in raw_toks if t not in common]
            val = varying[-1] if varying else (raw_toks[-1] if raw_toks else "done")
        else:
            val = raw_toks[-1] if raw_toks else "done"
        self._slots[f"slot_{verb}"] = val
        return self.entities()

    def entities(self):
        """Return structured entity map built solely from induced text slots."""
        return {self._entity_key: dict(self._slots)}
