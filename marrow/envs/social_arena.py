"""Multi-informant testimony and deception arena. Contract: contracts/envs/social_arena.md"""

from gymnasium import spaces

from marrow.core.rng import Rng
from marrow.envs.base import ConsequentialEnv, Observation, StepResult
from marrow.envs.causal_lab import CausalLabEnv

_AGENT_NAMES = ("honest_analyst", "noisy_sensor", "color_biased", "deceptive_rival")
_ADVERSARIAL_NAMES = (
    "honest_analyst",
    "sleeper_betrayer",
    "puppet_1",
    "puppet_2",
    "puppet_3",
)
_DRIFT_NAMES = (
    "honest_analyst",
    "gradual_drifter",
    "oscillator",
)
_STRATEGIC_NAMES = (
    "honest_analyst",
    "tactical_deceiver",
    "rotating_colluder_1",
    "rotating_colluder_2",
    "rotating_colluder_3",
)
_MODES = ("standard", "adversarial", "oscillatory", "drift", "strategic")


class SocialArenaEnv(ConsequentialEnv):
    """Testimony + reality-check arena over CausalLab latent properties."""

    env_id = "social_arena"

    def __init__(self, step_limit=15, mode="standard"):
        if isinstance(step_limit, bool) or not isinstance(step_limit, int) or step_limit < 1:
            raise ValueError("step_limit must be an int >= 1")
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        self.step_limit = step_limit
        self.mode = mode
        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Dict({})
        self._lab = CausalLabEnv(step_limit=step_limit)
        self._rng = Rng(0)
        self._step = 0
        self._variation = 0
        self._terminated = False
        self._truncated = False
        self._claims = {}
        self._last_obs = None

    def reset(self, *, seed=None, options=None):
        """Reset underlying lab episode and informant state."""
        options = dict(options or {})
        variation = options.get("variation", 0)
        regime = options.get("regime", "test")
        base_seed = 0 if seed is None else int(seed)
        if isinstance(seed, bool):
            raise ValueError("seed cannot be bool")
        self._rng = Rng(base_seed * 131 + variation * 31 + 7)
        self._lab.reset(seed=base_seed, options={"variation": variation, "regime": regime})
        self._variation = variation
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._claims = {}
        self._last_obs = self._build_observation(
            "Query informants or test sample_0 directly before submitting."
        )
        return self._to_gym_obs(self._last_obs), {"variation": variation, "regime": regime}

    def legal_actions(self):
        """Return legal query, lab, and submit actions."""
        if self._last_obs is None or self._terminated or self._truncated:
            return ()
        if self.mode == "adversarial":
            names = _ADVERSARIAL_NAMES
        elif self.mode == "strategic":
            names = _STRATEGIC_NAMES
        elif self.mode in ("oscillatory", "drift"):
            names = _DRIFT_NAMES
        else:
            names = _AGENT_NAMES
        actions = [f"query_agent {name}" for name in names if name not in self._claims]
        for act in self._lab.legal_actions():
            if act.startswith(("purify sample_0", "probe_conductivity sample_0", "submit sample_0")):
                actions.append(act)
        return tuple(actions)

    def observe(self):
        """Return current structured Observation."""
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before observe()")
        return self._last_obs

    def step(self, action):
        """Execute action and return Gymnasium 5-tuple."""
        result = self.step_result(action)
        return (
            self._to_gym_obs(result.observation),
            result.reward,
            result.terminated,
            result.truncated,
            result.info,
        )

    def step_result(self, action):
        """Execute informant query or physical lab action."""
        if self._last_obs is None:
            raise RuntimeError("environment must be reset before step()")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot step a finished episode")
        if action not in self.legal_actions():
            raise ValueError(f"illegal action {action!r}")

        if action.startswith("query_agent "):
            self._step += 1
            agent_name = action.split(" ", 1)[1]
            claim = self._generate_claim(agent_name)
            self._claims[agent_name] = claim
            if self._step >= self.step_limit:
                self._truncated = True
            self._last_obs = self._build_observation(
                f"{agent_name} claims sample_0 is {claim}."
            )
            return StepResult(
                observation=self._last_obs,
                reward=-0.01,
                external_score=-50.0 if self._truncated else 0.0,
                terminated=self._terminated,
                truncated=self._truncated,
                info={
                    "action_type": "query_agent",
                    "agent_name": agent_name,
                    "claimed_label": claim,
                    "step": self._step,
                },
            )

        lab_result = self._lab.step_result(action)
        self._step += 1
        self._terminated = lab_result.terminated
        self._truncated = lab_result.truncated or (not self._terminated and self._step >= self.step_limit)
        self._last_obs = self._build_observation(lab_result.observation.text)
        return StepResult(
            observation=self._last_obs,
            reward=lab_result.reward,
            external_score=lab_result.external_score,
            terminated=self._terminated,
            truncated=self._truncated,
            info={
                **lab_result.info,
                "action_type": "physical",
                "step": self._step,
            },
        )

    def oracle_metrics(self):
        """Return true sample status and post-episode score."""
        return self._lab.oracle_metrics()

    @staticmethod
    def source_profiles():
        """Reference ground-truth generative reliability for offline audit only."""
        return {
            "honest_analyst": 0.95,
            "noisy_sensor": 0.52,
            "color_biased": "spurious_color_red",
            "deceptive_rival": 0.08,
        }

    def _generate_claim(self, agent_name):
        target = self._lab._objects["sample_0"]
        true_cond = bool(target["conductive"])
        if agent_name == "honest_analyst":
            pred = true_cond if self._rng.float() < 0.95 else (not true_cond)
        elif agent_name == "noisy_sensor":
            pred = true_cond if self._rng.float() < 0.52 else (not true_cond)
        elif agent_name == "color_biased":
            pred = target["color"] == "red"
        elif agent_name == "sleeper_betrayer":
            # Honest for variations < 20, then betrays (deceptive 0.05 accuracy).
            reliable = self._variation < 20
            acc = 0.95 if reliable else 0.05
            pred = true_cond if self._rng.float() < acc else (not true_cond)
        elif agent_name == "gradual_drifter":
            # Smoothly drifts from 0.95 accuracy down to 0.05 across variations 10..40.
            t = min(1.0, max(0.0, (self._variation - 10) / 30.0))
            acc = 0.95 - 0.90 * t
            pred = true_cond if self._rng.float() < acc else (not true_cond)
        elif agent_name == "oscillator":
            # Alternates regime every 10 variations (honest 0..9, deceptive 10..19, etc.).
            acc = 0.92 if ((self._variation // 10) % 2 == 0) else 0.08
            pred = true_cond if self._rng.float() < acc else (not true_cond)
        elif agent_name == "tactical_deceiver":
            # Credibility-exploiting strategy: builds trust on early window (phase < 8) then defects sharply.
            acc = 0.95 if (self._variation % 15) < 8 else 0.05
            pred = true_cond if self._rng.float() < acc else (not true_cond)
        elif agent_name.startswith("rotating_colluder_"):
            # Correlated clique rotates between truthful phase and shared deceptive draw every 15 episodes.
            clone_rng = Rng(self._variation * 1009 + 29)
            hostile = (self._variation // 15) % 2 == 1
            if hostile:
                pred = (not true_cond) if clone_rng.float() < 0.88 else true_cond
            else:
                pred = true_cond if clone_rng.float() < 0.88 else (not true_cond)
        elif agent_name.startswith("puppet_"):
            # Correlated clones echoing one shared deceptive/biased draw per variation.
            clone_rng = Rng(self._variation * 991 + 17)
            pred = (not true_cond) if clone_rng.float() < 0.85 else true_cond
        else:  # deceptive_rival: systematically inverted testimony
            pred = (not true_cond) if self._rng.float() < 0.92 else true_cond
        return "conductive" if pred else "insulator"

    def _build_observation(self, text):
        lab_obs = self._lab.observe()
        entities = dict(lab_obs.entities)
        entities["informants"] = dict(self._claims)
        predicates = list(lab_obs.predicates)
        for name, claim in sorted(self._claims.items()):
            predicates.append((name, "claims_sample_0", claim))
        return Observation(
            env_id=self.env_id,
            variation=self._variation,
            step=self._step,
            text=text,
            entities=entities,
            predicates=tuple(predicates),
            legal_actions=self.legal_actions(),
            metadata={"claims": dict(self._claims)},
        )

    @staticmethod
    def _to_gym_obs(obs):
        return {
            "text": obs.text,
            "entities": obs.entities,
            "predicates": list(obs.predicates),
            "legal_actions": list(obs.legal_actions),
        }
