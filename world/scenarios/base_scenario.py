"""Abstract base class for all simulation scenarios."""

from __future__ import annotations

from abc import ABC, abstractmethod

from body.sim_config import SimConfig  # re-exported for subclass convenience


class BaseScenario(ABC):
    """Contract that every concrete scenario must satisfy.

    A scenario owns the physics loop for a specific robot configuration and
    task. Subclasses provide at least ``n_joints``, ``reset``, and ``step``.
    """

    @property
    @abstractmethod
    def n_joints(self) -> int:
        """Return the number of actuated joints in this scenario."""

    @abstractmethod
    def reset(self, seed: int | None = None):
        """Reset the scenario to an initial state and return the first observation.

        Args:
            seed: Optional integer seed for reproducibility.

        Returns:
            Initial ``Observation``.
        """

    @abstractmethod
    def step(self, action):
        """Advance the scenario by one timestep.

        Args:
            action: ``Action`` issued by the brain.

        Returns:
            ``(Observation, reward, done, info)`` tuple.
        """

    def render(self) -> None:
        """Default render: no-op. Override for visualization."""
