"""Gymnasium wrapper and factored state parser for ScienceWorld. Contract: contracts/envs/scienceworld_env.md"""

import re
from gymnasium import spaces

from marrow.envs.base import ConsequentialEnv, Observation, StepResult

_ROOM_RE = re.compile(r"This (?:outside location|room|location) is called the ([^.\n]+)", re.IGNORECASE)
_INV_RE = re.compile(r"In your inventory,\s*you see:\s*(.+)", re.IGNORECASE)
_FOCUS_RE = re.compile(r"focus on (?:the )?([^.,\n]+)", re.IGNORECASE)
_FIND_RE = re.compile(r"your task is to find (?:a\(n\)\s+|an\s+|a\s+)?([^.,\n]+)", re.IGNORECASE)
_VERB_OBJ_RE = re.compile(r"your task is to (?:boil|melt|freeze)\s+([^.,\n]+)", re.IGNORECASE)
_LOCATED_RE = re.compile(r"located around (?:the )?([^.,\n]+)", re.IGNORECASE)
_PLACE_RE = re.compile(r"(?:place|move) it (?:in|to) (?:the )?([^.,\n]+)", re.IGNORECASE)
_IN_ROOM_RE = re.compile(r"^(.+?)\s+in\s+(?:the\s+)?([^.,\n]+)$", re.IGNORECASE)
_COND_POS_RE = re.compile(r"if it is (?:electrically )?conductive[^.\n]*?place it in (?:the )?([^.,\n]+)", re.IGNORECASE)
_COND_NEG_RE = re.compile(r"if it is (?:electrically )?(?:non-?conductive|an insulator)[^.\n]*?place it in (?:the )?([^.,\n]+)", re.IGNORECASE)
_DOOR_RE = re.compile(r"a door to (?:the )?([^(\n]+?)\s*(?:\(([^)]+)\))?$", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9_-]+")


def parse_scienceworld_observation(task_description, observation_text, valid_actions):
    """Extract factored entities, visible objects, doors, and goal roles without hidden state."""
    text = str(observation_text or "")
    task = str(task_description or "")
    room_match = _ROOM_RE.search(text)
    room = room_match.group(1).strip().lower() if room_match else "unknown_room"

    inv_match = _INV_RE.search(text)
    inv_raw = inv_match.group(1).strip().lower() if inv_match else ""
    inventory = []
    if inv_raw and "nothing" not in inv_raw:
        inventory = [part.strip(" .") for part in inv_raw.split(",") if part.strip(" .")]

    # Parse visible objects and doors from indented room lines.
    visible_objects = []
    closed_doors = []
    open_doors = []
    in_see = False
    in_also = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        lower = line.lower()
        if "in it, you see:" in lower or "here you see:" in lower:
            in_see, in_also = True, False
            continue
        if "you also see:" in lower:
            in_see, in_also = False, True
            continue
        if not raw_line.startswith("\t") and not raw_line.startswith("    "):
            in_see = in_also = False
        if in_see and line:
            cleaned = re.sub(r"^(?:a|an|the)\s+", "", lower)
            cleaned = re.sub(r"^substance called\s+", "", cleaned).strip(" .")
            if cleaned:
                visible_objects.append(cleaned)
        elif in_also and line:
            dm = _DOOR_RE.search(lower)
            if dm:
                dest = dm.group(1).strip()
                state_txt = (dm.group(2) or "").lower()
                if "closed" in state_txt:
                    closed_doors.append(dest)
                else:
                    open_doors.append(dest)

    raw_focus = {m.group(1).strip().lower() for m in _FOCUS_RE.finditer(task)}
    raw_find = {m.group(1).strip().lower() for m in _FIND_RE.finditer(task)}
    raw_vobj = {m.group(1).strip().lower() for m in _VERB_OBJ_RE.finditer(task)}
    specific_targets = raw_find | raw_vobj
    goal_targets = sorted(specific_targets if specific_targets else raw_focus)

    search_rooms_set = {m.group(1).strip().lower() for m in _LOCATED_RE.finditer(task)}
    drop_rooms_set = set()
    goal_boxes_set = set()
    for m in _PLACE_RE.finditer(task):
        box_expr = m.group(1).strip().lower()
        rm = _IN_ROOM_RE.match(box_expr)
        if rm:
            goal_boxes_set.add(rm.group(1).strip())
            drop_rooms_set.add(rm.group(2).strip())
        else:
            goal_boxes_set.add(box_expr)
    goal_rooms = sorted(search_rooms_set | drop_rooms_set)
    search_rooms = sorted(search_rooms_set)
    drop_rooms = sorted(drop_rooms_set)
    goal_boxes = sorted(goal_boxes_set)
    pos_match = _COND_POS_RE.search(task)
    neg_match = _COND_NEG_RE.search(task)
    positive_box = pos_match.group(1).strip().lower() if pos_match else ""
    negative_box = neg_match.group(1).strip().lower() if neg_match else ""

    verbs = sorted({action.split()[0].lower() for action in valid_actions if action.strip()})
    entities = {
        "agent": {
            "room": room,
            "inventory_count": len(inventory),
            "inventory": tuple(inventory[:8]),
        },
        "goal": {
            "targets": tuple(goal_targets),
            "rooms": tuple(goal_rooms),
            "search_rooms": tuple(search_rooms),
            "drop_rooms": tuple(drop_rooms),
            "boxes": tuple(goal_boxes),
            "positive_box": positive_box,
            "negative_box": negative_box,
        },
        "room_state": {
            "visible": tuple(visible_objects[:24]),
            "closed_doors": tuple(closed_doors[:12]),
            "open_doors": tuple(open_doors[:12]),
        },
        "task": {
            "tokens": tuple(sorted(set(_WORD_RE.findall(task.lower())))[:12]),
        },
        "affordances": {
            "action_count": len(valid_actions),
            "verbs": tuple(verbs[:16]),
        },
    }
    predicates = [("agent", "room", room)]
    for tgt in goal_targets:
        predicates.append(("goal", "target", tgt))
    for grm in goal_rooms:
        predicates.append(("goal", "room", grm))
    for item in inventory[:8]:
        predicates.append(("inventory", "has", item))
    for verb in verbs[:16]:
        predicates.append(("affordance", "verb", verb))
    return entities, tuple(predicates)


class ScienceWorldConsequentialEnv(ConsequentialEnv):
    """ConsequentialEnv adapter over ScienceWorld 1.2.3."""

    env_id = "scienceworld"

    def __init__(self, task_name="test-conductivity-of-unknown-substances", step_limit=50):
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("task_name must be a non-empty string")
        if isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1:
            raise ValueError("step_limit must be an int >= 1")
        self.task_name = task_name
        self.step_limit = step_limit
        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Dict({})
        self._episode = None
        self._variation = 0
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._last_record = None
        self._last_obs = None

    def _ensure_episode(self):
        if self._episode is None:
            from marrow.environments.scienceworld import Episode

            self._episode = Episode(step_limit=self.step_limit, record_experience=False)

    def reset(self, *, seed=None, options=None):
        """Reset ScienceWorld to an explicit variation."""
        self._ensure_episode()
        options = dict(options or {})
        variation = options.get("variation", 0)
        if isinstance(variation, bool) or not isinstance(variation, int) or variation < 0:
            raise ValueError("variation must be an int >= 0")
        self._variation = variation
        self._step = 0
        self._terminated = False
        self._truncated = False
        record = self._episode.reset(self.task_name, variation=variation)
        self._last_record = record
        self._last_obs = self._to_observation(record)
        return self._to_gym_obs(self._last_obs), {"variation": variation, "task_name": self.task_name}

    def legal_actions(self):
        """Return currently valid action strings from ScienceWorld."""
        if self._last_record is None or self._terminated or self._truncated:
            return ()
        return tuple(self._last_record.get("valid_actions", ()))

    def observe(self):
        """Return current structured Observation."""
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before observe()")
        return self._last_obs

    def step(self, action):
        """Execute one legal action and return Gymnasium 5-tuple."""
        result = self.step_result(action)
        return (
            self._to_gym_obs(result.observation),
            result.reward,
            result.terminated,
            result.truncated,
            result.info,
        )

    def step_result(self, action):
        """Execute one legal action and return StepResult."""
        if self._last_record is None:
            raise RuntimeError("environment must be reset before step()")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot step an already finished episode")
        if action not in self.legal_actions():
            raise ValueError(f"illegal ScienceWorld action {action!r}")

        self._step += 1
        record = self._episode.step(action)
        self._last_record = record
        done = bool(record.get("done", False))
        score = float(record.get("score", 0.0))
        if done and self._step >= self.step_limit and score < 100.0:
            self._truncated = True
        elif done:
            self._terminated = True
        elif self._step >= self.step_limit:
            self._truncated = True

        self._last_obs = self._to_observation(record)
        return StepResult(
            observation=self._last_obs,
            reward=float(record.get("reward", 0.0)),
            external_score=score,
            terminated=self._terminated,
            truncated=self._truncated,
            info={
                "external_score": score,
                "solved": score == 100.0,
                "variation": self._variation,
                "step": self._step,
            },
        )

    def oracle_metrics(self):
        """Return post-episode metrics."""
        score = float(self._last_record.get("score", 0.0)) if self._last_record else 0.0
        return {
            "external_score": score,
            "solved": score == 100.0,
            "steps": self._step,
            "variation": self._variation,
            "task_name": self.task_name,
        }

    def close(self):
        """Shut down the ScienceWorld JVM instance."""
        if self._episode is not None:
            self._episode.close()
            self._episode = None

    def _to_observation(self, record):
        valid_actions = tuple(record.get("valid_actions", ()))
        entities, predicates = parse_scienceworld_observation(
            record.get("task_description", ""),
            record.get("observation", ""),
            valid_actions,
        )
        return Observation(
            env_id=self.env_id,
            variation=self._variation,
            step=self._step,
            text=f"{record.get('task_description', '')}\n{record.get('observation', '')}",
            entities=entities,
            predicates=predicates,
            legal_actions=valid_actions,
            metadata={"task_name": self.task_name},
        )

    @staticmethod
    def _to_gym_obs(obs):
        return {
            "text": obs.text,
            "entities": obs.entities,
            "predicates": list(obs.predicates),
            "legal_actions": list(obs.legal_actions),
        }
