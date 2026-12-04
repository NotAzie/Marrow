"""Relational text-action parsing and goal-role lifting. Contract: contracts/epistemic/text_grounding.md"""

import re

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
