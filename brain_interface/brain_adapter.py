"""Abstract base class for all brain/AI adapters."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any
from body.sensors_actuators.observation import Observation, Action


class BrainAdapter(ABC):
    """Contract for any brain or AI policy that drives the simulated body."""

    @abstractmethod
    def perceive(self, obs: Observation, symbolic_context: Any | None = None) -> None:
        """Receive and store an observation, optionally with a symbolic context summary."""
        ...

    @abstractmethod
    def decide(self) -> Action:
        """Produce an action based on the last perceived observation."""
        ...

    @abstractmethod
    def learn_step(self, obs: Observation, action: Action, reward: float, next_obs: Observation, done: bool) -> None:
        """Record a transition for offline or online learning."""
        ...
