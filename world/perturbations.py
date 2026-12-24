"""External perturbation signal generator for simulation scenarios."""

from __future__ import annotations

import numpy as np


class Perturbations:
    """Generates additive perturbation torques for a simulation scenario.

    Two modes are supported:

    - ``'periodic'``: deterministic sinusoidal signal driven by an internal
      step counter.
    - ``'stochastic'``: uniform random noise sampled from the provided rng.

    Args:
        mode:      Either ``'periodic'`` or ``'stochastic'``.
        amplitude: Peak magnitude of the perturbation.
        frequency: Oscillation frequency in Hz (used only in periodic mode).

    Raises:
        ValueError: If ``mode`` is not ``'periodic'`` or ``'stochastic'``.
    """

    def __init__(
        self,
        mode: str,
        amplitude: float,
        frequency: float = 1.0,
    ) -> None:
        if mode not in ("periodic", "stochastic"):
            raise ValueError(
                f"mode must be 'periodic' or 'stochastic', got '{mode}'"
            )
        self._mode = mode
        self._amplitude = amplitude
        self._frequency = frequency
        self._step_count: int = 0

    def sample(self, rng: np.random.Generator) -> float:
        """Return the next perturbation sample and advance the internal counter.

        In periodic mode the rng argument is ignored; output is fully
        determined by self._step_count.

        Args:
            rng: NumPy random Generator used in stochastic mode.

        Returns:
            Perturbation value in the same units as the amplitude.
        """
        if self._mode == "periodic":
            value = self._amplitude * np.sin(
                2 * np.pi * self._frequency * self._step_count
            )
        else:
            value = rng.uniform(-self._amplitude, self._amplitude)

        self._step_count += 1
        return float(value)

    def reset(self) -> None:
        """Reset the internal step counter to zero."""
        self._step_count = 0
