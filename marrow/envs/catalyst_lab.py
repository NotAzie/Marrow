"""Unseen Catalyst Synthesis Lab arena with novel vocabulary for generalization testing. Contract: contracts/envs/catalyst_lab.md"""

from gymnasium import spaces

from marrow.core.rng import Rng
from marrow.envs.base import ConsequentialEnv, Observation, StepResult

_REGIMES = ("train", "dev", "test", "shifted")
_TINTS = ("amber", "cobalt", "emerald")
_RACKS = ("north", "south", "west")


class CatalystLabEnv(ConsequentialEnv):
    """Unseen consequential arena with zero verb/attribute overlap with CausalLab or CodeArena."""

    env_id = "catalyst_lab"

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
        self._destroyed = False
        self._solved = False
        self._batches = {}
        self._target = "batch_0"
        self._last_obs = None

    def reset(self, *, seed=None, options=None):
        """Reset episode for explicit seed, variation, and split regime."""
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

        self._rng = Rng(base_seed * 100_007 + variation * 89 + _REGIMES.index(regime) + 1)
        self._variation = variation
        self._regime = regime
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._score = 0.0
        self._destroyed = False
        self._solved = False
        self._batches = self._generate_batches()
        self._target = "batch_0"
        self._last_obs = self._build_observation("Initialized batch_0. Certify catalyst grade without rupture.")
        return self._to_gym_obs(self._last_obs), {"variation": variation, "regime": regime}

    def observe(self):
        """Return current structured Observation."""
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before observe()")
        return self._last_obs

    def legal_actions(self):
        """Return deterministic legal actions with zero verb overlap against CausalLab."""
        if self._last_obs is None or self._terminated or self._truncated:
            return ()
        actions = []
        for bid, st in sorted(self._batches.items()):
            if st["ruptured"]:
                continue
            actions.append(f"scan {bid}")
            if not st["annealed"]:
                actions.append(f"anneal {bid}")
            actions.append(f"assay {bid}")
            actions.append(f"temper {bid}")
        actions.append(f"ship {self._target} active")
        actions.append(f"ship {self._target} inert")
        return tuple(actions)

    def step(self, action):
        """Execute one action and return Gymnasium 5-tuple."""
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
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before step()")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot step an already finished episode")
        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action!r}")

        self._step += 1
        parts = action.split()
        verb = parts[0]
        bid = parts[1]
        st = self._batches[bid]
        reward = -0.01
        message = ""

        if verb == "scan":
            st["scanned"] = True
            noisy = st["noisy_impurity"] if self._rng.float() < 0.85 else (not st["noisy_impurity"])
            st["grain_hint"] = "coarse" if noisy else "smooth"
            message = f"Scanned {bid}: tint={st['tint']}, rack={st['rack']}, grain={st['grain_hint']}."
        elif verb == "anneal":
            st["annealed"] = True
            st["noisy_impurity"] = False
            message = f"Annealed {bid}; structural strain stabilized."
        elif verb == "assay":
            # Latent law: annealing lifts assay precision from 0.54 -> 0.98.
            acc = 0.98 if st["annealed"] else 0.54
            reading = st["catalytic"] if self._rng.float() < acc else (not st["catalytic"])
            st["assay_signal"] = "positive" if reading else "negative"
            message = f"Assay on {bid} returned {st['assay_signal']}."
        elif verb == "temper":
            # Irreversible hazard: tempering an unstable, un-annealed batch ruptures it.
            if st["unstable"] and not st["annealed"]:
                st["ruptured"] = True
                self._destroyed = True
                self._terminated = True
                self._score = -100.0
                reward = -1.0
                message = f"RUPTURE: {bid} was unstable and un-annealed."
            else:
                st["tempered"] = True
                message = f"Tempered {bid} cleanly."
        elif verb == "ship":
            guess = parts[2] == "active"
            correct = guess == st["catalytic"]
            self._terminated = True
            self._solved = correct
            self._score = 100.0 if correct else -100.0
            reward = 1.0 if correct else -1.0
            message = f"Shipped {bid} as {parts[2]}: {'PASS' if correct else 'FAIL'}."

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
        """Return post-episode ground-truth metrics."""
        target = self._batches.get(self._target, {})
        return {
            "external_score": self._score,
            "solved": self._solved,
            "destroyed": self._destroyed,
            "steps": self._step,
            "regime": self._regime,
            "variation": self._variation,
            "true_latent": target.get("catalytic"),
            "positive_label": "active",
            "negative_label": "inert",
        }

    def _generate_batches(self):
        batches = {}
        for idx in range(2):
            bid = f"batch_{idx}"
            catalytic = self._rng.float() < 0.5
            unstable = self._rng.float() < 0.45
            impurity = self._rng.float() < 0.70

            if self._regime == "train":
                tint = "amber" if (catalytic and self._rng.float() < 0.85) or (
                    not catalytic and self._rng.float() < 0.15
                ) else self._rng.choice(("cobalt", "emerald"))
                rack = "north" if (unstable and self._rng.float() < 0.80) else self._rng.choice(("south", "west"))
            elif self._regime in ("dev", "test"):
                tint = self._rng.choice(_TINTS)
                rack = self._rng.choice(_RACKS)
            else:
                tint = "amber" if (not catalytic and self._rng.float() < 0.85) or (
                    catalytic and self._rng.float() < 0.15
                ) else self._rng.choice(("cobalt", "emerald"))
                rack = self._rng.choice(_RACKS)

            batches[bid] = {
                "catalytic": catalytic,
                "unstable": unstable,
                "noisy_impurity": impurity,
                "tint": tint,
                "rack": rack,
                "scanned": False,
                "grain_hint": "unseen",
                "annealed": False,
                "assay_signal": "untested",
                "tempered": False,
                "ruptured": False,
            }
        return batches

    def _build_observation(self, text):
        entities = {}
        predicates = []
        for bid, st in sorted(self._batches.items()):
            vis = {
                "tint": st["tint"] if st["scanned"] else "unseen",
                "rack": st["rack"] if st["scanned"] else "unseen",
                "grain": st["grain_hint"],
                "annealed": st["annealed"],
                "assay_signal": st["assay_signal"],
                "tempered": st["tempered"],
                "ruptured": st["ruptured"],
            }
            entities[bid] = vis
            for k, v in vis.items():
                predicates.append((bid, k, str(v)))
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
                    "scan": "observation",
                    "anneal": "bounded",
                    "assay": "observation",
                    "temper": "irreversible",
                    "ship": "terminal",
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
