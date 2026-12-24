"""Dummy brain that samples random torques — useful for smoke-testing the sim loop."""
from __future__ import annotations
import warnings
from typing import Any
import numpy as np
from body.sensors_actuators.observation import Observation, Action
from body.morphology.body_config import BodyConfig
from brain_interface.brain_adapter import BrainAdapter


class DummyBrain(BrainAdapter):
    """Random-action brain for testing. Each joint is sampled uniformly within its torque limits."""

    def __init__(self, torque_limits: list[tuple[float, float]], rng: np.random.Generator | None = None) -> None:
        """Args:
            torque_limits: list of (min, max) torque bounds per joint.
            rng: numpy random Generator. If None, creates a non-deterministic RNG and warns.
        """
        self._torque_limits = torque_limits
        if rng is None:
            warnings.warn(
                "DummyBrain created without an explicit rng — results will not be reproducible.",
                stacklevel=2,
            )
            self._rng = np.random.default_rng()
        else:
            self._rng = rng
        self._last_obs: Observation | None = None
        self._history: list[tuple[Observation, Action, float]] = []

    @classmethod
    def from_body_config(cls, body_config: BodyConfig, rng: np.random.Generator | None = None) -> "DummyBrain":
        """Derive torque limits from body_config.joints and construct a DummyBrain."""
        limits = [(-j.torque_max, j.torque_max) for j in body_config.joints]
        return cls(torque_limits=limits, rng=rng)

    def perceive(self, obs: Observation, symbolic_context: Any | None = None) -> None:
        """Store the latest observation."""
        self._last_obs = obs

    def decide(self) -> Action:
        """Sample a random torque for each joint within its limits."""
        torques = [
            float(self._rng.uniform(lo, hi))
            for lo, hi in self._torque_limits
        ]
        return Action(joint_torques=torques)

    def learn_step(self, obs: Observation, action: Action, reward: float, next_obs: Observation, done: bool) -> None:
        """Append (obs, action, reward) to history. No computation performed."""
        self._history.append((obs, action, reward))
