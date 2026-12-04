"""Standardized consequential environment interface. Contract: contracts/envs/base.md"""

from dataclasses import dataclass, field
import gymnasium as gym


@dataclass(frozen=True)
class Observation:
    """Agent-visible observation without hidden ground-truth labels."""

    env_id: str
    variation: int
    step: int
    text: str
    entities: dict
    predicates: tuple
    legal_actions: tuple
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class StepResult:
    """Authoritative step outcome returned by the external environment."""

    observation: Observation
    reward: float
    external_score: float
    terminated: bool
    truncated: bool
    info: dict = field(default_factory=dict)


class ConsequentialEnv(gym.Env):
    """Base class for external environments with detached verification."""

    metadata = {"render_modes": ["ansi"]}
    env_id = "base"

    def legal_actions(self):
        """Return currently legal action strings."""
        raise NotImplementedError

    def oracle_metrics(self):
        """Return post-episode evaluation metrics without leaking into observations."""
        return {}
