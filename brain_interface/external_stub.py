"""Stub for connecting an external AI (LLM, RL policy, etc.) to the brain interface."""
from __future__ import annotations
from typing import Any
from body.sensors_actuators.observation import Observation, Action
from brain_interface.brain_adapter import BrainAdapter


class ExternalBrainStub(BrainAdapter):
    """Placeholder adapter for a future external AI. Raises NotImplementedError on every method."""

    def perceive(self, obs: Observation, symbolic_context: Any | None = None) -> None:
        """Send observation to the external AI.

        WARNING: This method is NOT thread-safe. Ensure the caller serializes
        access if perceive() and decide() may be called from different threads.
        """
        raise NotImplementedError("Implement this to forward obs to your external AI.")

    def decide(self) -> Action:
        """Request an action from the external AI.

        WARNING: This method is NOT thread-safe. Ensure the caller serializes
        access if perceive() and decide() may be called from different threads.
        """
        raise NotImplementedError("Implement this to retrieve an action from your external AI.")

    def learn_step(self, obs: Observation, action: Action, reward: float, next_obs: Observation, done: bool) -> None:
        """Send a transition to the external AI for learning."""
        raise NotImplementedError("Implement this to forward the transition to your external AI.")
