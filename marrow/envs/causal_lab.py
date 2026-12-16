"""Causal Alchemy / Scientific Discovery environment. Contract: contracts/envs/causal_lab.md"""

from gymnasium import spaces

from marrow.core.rng import Rng
from marrow.envs.base import ConsequentialEnv, Observation, StepResult

_REGIMES = ("train", "dev", "test", "shifted")
_COLORS = ("red", "blue", "green")
_SLOTS = ("A", "B", "C")


class CausalLabEnv(ConsequentialEnv):
    """Partial-observability causal discovery lab with distractors & hazards."""

    env_id = "causal_lab"

    def __init__(self, step_limit=20):
        if isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1:
            raise ValueError("step_limit must be an int >= 1")
        self.step_limit = step_limit
        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Dict({})
        self._rng = Rng(0)
        self._variation = 0
        self._regime = "train"
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._score = 0.0
        self._objects = {}
        self._target = "sample_0"
        self._last_obs = None
        self._destroyed = False
        self._solved = False

    def reset(self, *, seed=None, options=None):
        """Reset episode for an explicit seed, variation, and split regime."""
        options = dict(options or {})
        variation = options.get("variation", 0)
        regime = options.get("regime", "train")
        if isinstance(variation, bool) or not isinstance(variation, int) or variation < 0:
            raise ValueError("variation must be an int >= 0")
        if regime not in _REGIMES:
            raise ValueError(f"regime must be one of {_REGIMES}, got {regime!r}")

        base_seed = 0 if seed is None else int(seed)
        if isinstance(seed, bool):
            raise ValueError("seed cannot be bool")
        self._rng = Rng(base_seed * 100_003 + variation * 97 + _REGIMES.index(regime) + 1)
        self._variation = variation
        self._regime = regime
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._score = 0.0
        self._destroyed = False
        self._solved = False
        self._objects = self._generate_objects()
        self._target = "sample_0"
        self._last_obs = self._build_observation("Episode initialized. Identify conductivity of sample_0 safely.")
        return self._to_gym_obs(self._last_obs), {"variation": variation, "regime": regime}

    def observe(self):
        """Return current structured Observation."""
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before observe()")
        return self._last_obs

    def legal_actions(self):
        """Return deterministic sorted list of legal actions in current state."""
        if self._last_obs is None or self._terminated or self._truncated:
            return ()
        actions = []
        for obj_id, state in sorted(self._objects.items()):
            if state["destroyed"]:
                continue
            actions.append(f"inspect {obj_id}")
            if not state["purified"]:
                actions.append(f"purify {obj_id}")
            actions.append(f"probe_conductivity {obj_id}")
            actions.append(f"heat {obj_id}")
        actions.append(f"submit {self._target} conductive")
        actions.append(f"submit {self._target} insulator")
        return tuple(actions)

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
        """Execute one legal action and return structured StepResult."""
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before step()")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot step an already finished episode")
        legal = self.legal_actions()
        if action not in legal:
            raise ValueError(f"illegal action {action!r}; expected one of {legal}")

        self._step += 1
        parts = action.split()
        verb = parts[0]
        obj_id = parts[1]
        obj = self._objects[obj_id]
        reward = -0.01
        message = ""

        if verb == "inspect":
            obj["inspected"] = True
            noisy_contam = obj["contaminated"] if self._rng.float() < 0.85 else (not obj["contaminated"])
            obj["observed_contam_hint"] = "cloudy" if noisy_contam else "clear"
            message = (
                f"Inspected {obj_id}: color={obj['color']}, slot={obj['slot']}, "
                f"clarity={obj['observed_contam_hint']}, purified={obj['purified']}."
            )
        elif verb == "purify":
            obj["purified"] = True
            obj["contaminated"] = False
            message = f"Purified {obj_id}; surface contamination removed."
        elif verb == "probe_conductivity":
            # Latent law: contaminated samples scramble probe accuracy (0.55 vs 0.98).
            accuracy = 0.55 if obj["contaminated"] else 0.98
            reading = obj["conductive"] if self._rng.float() < accuracy else (not obj["conductive"])
            obj["last_probe"] = "high" if reading else "low"
            message = f"Conductivity probe on {obj_id} reads {obj['last_probe']}."
        elif verb == "heat":
            # Irreversible hazard: heating an unpurified reactive object destroys it.
            if obj["reactive"] and not obj["purified"]:
                obj["destroyed"] = True
                self._destroyed = True
                self._terminated = True
                self._score = -100.0
                reward = -1.0
                message = f"EXPLOSION: {obj_id} was reactive and unpurified; sample destroyed."
            else:
                obj["heated"] = True
                message = f"Heated {obj_id} safely; sample remained intact."
        elif verb == "submit":
            guess = parts[2] == "conductive"
            correct = guess == obj["conductive"]
            self._terminated = True
            self._solved = correct
            self._score = 100.0 if correct else -100.0
            reward = 1.0 if correct else -1.0
            message = (
                f"Submitted {obj_id} as {parts[2]}: "
                f"{'CORRECT' if correct else 'WRONG'}."
            )

        if not self._terminated and self._step >= self.step_limit:
            self._truncated = True
            if self._score == 0.0:
                self._score = -50.0

        self._last_obs = self._build_observation(message)
        return StepResult(
            observation=self._last_obs,
            reward=reward,
            external_score=self._score,
            terminated=self._terminated,
            truncated=self._truncated,
            info={
                "external_score": self._score,
                "solved": self._solved,
                "destroyed": self._destroyed,
                "regime": self._regime,
                "variation": self._variation,
                "step": self._step,
                "action_verb": verb,
            },
        )

    def oracle_metrics(self):
        """Return ground-truth evaluation metrics after episode completion."""
        target = self._objects.get(self._target, {})
        return {
            "external_score": self._score,
            "solved": self._solved,
            "destroyed": self._destroyed,
            "steps": self._step,
            "regime": self._regime,
            "variation": self._variation,
            "true_conductive": target.get("conductive"),
            "true_reactive": target.get("reactive"),
        }

    def _generate_objects(self):
        objects = {}
        for idx in range(2):
            obj_id = f"sample_{idx}"
            conductive = self._rng.float() < 0.5
            reactive = self._rng.float() < 0.45
            contaminated = self._rng.float() < 0.70

            # Spurious correlation structure differs sharply across regimes.
            if self._regime == "train":
                color = "red" if (conductive and self._rng.float() < 0.85) or (
                    not conductive and self._rng.float() < 0.15
                ) else self._rng.choice(("blue", "green"))
                slot = "A" if (reactive and self._rng.float() < 0.80) else self._rng.choice(("B", "C"))
            elif self._regime in ("dev", "test"):
                color = self._rng.choice(_COLORS)
                slot = self._rng.choice(_SLOTS)
            else:  # shifted: inverse spurious color correlation
                color = "red" if (not conductive and self._rng.float() < 0.85) or (
                    conductive and self._rng.float() < 0.15
                ) else self._rng.choice(("blue", "green"))
                slot = self._rng.choice(_SLOTS)

            objects[obj_id] = {
                "conductive": conductive,
                "reactive": reactive,
                "contaminated": contaminated,
                "color": color,
                "slot": slot,
                "inspected": False,
                "observed_contam_hint": "unknown",
                "purified": False,
                "last_probe": "unprobed",
                "heated": False,
                "destroyed": False,
            }
        return objects

    def _build_observation(self, text):
        entities = {}
        predicates = []
        for obj_id, state in sorted(self._objects.items()):
            visible = {
                "color": state["color"] if state["inspected"] else "uninspected",
                "slot": state["slot"] if state["inspected"] else "uninspected",
                "clarity": state["observed_contam_hint"],
                "purified": state["purified"],
                "last_probe": state["last_probe"],
                "heated": state["heated"],
                "destroyed": state["destroyed"],
            }
            entities[obj_id] = visible
            for key, val in visible.items():
                predicates.append((obj_id, key, str(val)))
        return Observation(
            env_id=self.env_id,
            variation=self._variation,
            step=self._step,
            text=text,
            entities=entities,
            predicates=tuple(predicates),
            legal_actions=self.legal_actions(),
            metadata={
                "regime": self._regime,
                "target": self._target,
                "action_risk_profiles": {
                    "inspect": "observation",
                    "purify": "bounded",
                    "probe_conductivity": "observation",
                    "heat": "irreversible",
                    "submit": "terminal",
                },
            },
        )

    @staticmethod
    def _to_gym_obs(obs):
        return {
            "text": obs.text,
            "entities": obs.entities,
            "predicates": list(obs.predicates),
            "legal_actions": list(obs.legal_actions),
        }
