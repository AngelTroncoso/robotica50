"""Pure physics step for a 1-DOF inverted pendulum using semi-implicit Euler."""

from __future__ import annotations

import numpy as np


def step_physics(
    state: np.ndarray,
    torque: float,
    dt: float,
    gravity: float,
    length: float,
    mass: float,
    friction: float,
) -> np.ndarray:
    """Advance pendulum state by one timestep using semi-implicit Euler integration.

    The integration scheme is::

        alpha     = (gravity / length) * sin(theta)
                    + (torque - friction * omega) / (mass * length²)
        omega_new = omega + alpha * dt
        theta_new = theta + omega_new * dt

    Args:
        state:   Shape-(2,) array ``[theta (rad), omega (rad/s)]``.
        torque:  Applied torque in N·m.
        dt:      Timestep in seconds.
        gravity: Gravitational acceleration in m/s² (negative for downward).
        length:  Pendulum length in metres (must be > 0).
        mass:    Pendulum mass in kg (must be > 0).
        friction: Viscous friction coefficient (N·m·s/rad).

    Returns:
        New state array ``[theta_new, omega_new]``. The input ``state`` is
        never mutated.
    """
    theta = state[0]
    omega = state[1]
    alpha = (gravity / length) * np.sin(theta) + (torque - friction * omega) / (mass * length**2)
    omega_new = omega + alpha * dt
    theta_new = theta + omega_new * dt
    return np.array([theta_new, omega_new])
