from __future__ import annotations

import sys

import numpy as np

from body.morphology.joint import Joint

_VALID_ATTRIBUTES = {"position", "velocity", "torque"}


class Sensor:
    """Reads one scalar attribute from a Joint, optionally adding Gaussian noise.

    Args:
        joint: The joint to read from.
        attribute: One of 'position', 'velocity', or 'torque'.
        noise_std: Standard deviation of zero-mean Gaussian noise. 0 = no noise.
        rng: NumPy random Generator. Required for determinism when noise_std > 0.
             If None and noise_std > 0, a non-seeded Generator is created and a
             warning is written to stderr.
    """

    def __init__(
        self,
        joint: Joint,
        attribute: str,
        noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        if attribute not in _VALID_ATTRIBUTES:
            raise ValueError(
                f"attribute must be one of {_VALID_ATTRIBUTES}, got '{attribute}'"
            )
        if noise_std < 0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")

        self._joint = joint
        self._attribute = attribute
        self._noise_std = noise_std

        if noise_std > 0 and rng is None:
            print(
                "WARNING: Sensor created with noise_std > 0 but no rng supplied; "
                "using non-deterministic default_rng(). Pass an explicit rng for "
                "reproducible results.",
                file=sys.stderr,
            )
            self._rng: np.random.Generator | None = np.random.default_rng()
        else:
            self._rng = rng

    def read(self) -> float:
        """Return the joint attribute value, with noise added if configured."""
        value: float = getattr(self._joint, self._attribute)
        if self._noise_std > 0 and self._rng is not None:
            value += float(self._rng.normal(0, self._noise_std))
        return value
