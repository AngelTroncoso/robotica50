from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Joint:
    """Mutable dataclass representing a single rotational degree of freedom.

    Locking invariant: clamp_position and apply_friction return immediately
    when locked=True. The actuator also returns (0.0, False) for a locked
    joint. Joint itself does not enforce the invariant on arbitrary external
    writes — the physics layer and actuator are responsible.
    """

    name: str
    position: float          # radians
    velocity: float          # rad/s
    torque: float            # N·m (last applied)
    limits: tuple[float, float]   # (min_rad, max_rad)
    torque_max: float
    friction: float          # viscous coefficient
    inertia: float           # kg·m²
    locked: bool = False

    def __post_init__(self) -> None:
        if self.limits[0] > self.limits[1]:
            raise ValueError(
                f"limits[0] must be <= limits[1], got {self.limits}"
            )
        if self.torque_max <= 0:
            raise ValueError(
                f"torque_max must be > 0, got {self.torque_max}"
            )
        if self.inertia <= 0:
            raise ValueError(
                f"inertia must be > 0, got {self.inertia}"
            )

    def clamp_position(self) -> None:
        """Clamp self.position to [limits[0], limits[1]].

        Returns immediately if locked=True.
        """
        if self.locked:
            return
        self.position = max(self.limits[0], min(self.limits[1], self.position))

    def apply_friction(self, dt: float) -> None:
        """Apply viscous friction: self.velocity -= friction * velocity * dt.

        Returns immediately if locked=True.

        IMPORTANT: must NOT be called after step_physics for the same joint,
        because step_physics already incorporates the identical friction term
        in its ODE. This method exists for non-ODE-driven joint updates only.
        """
        if self.locked:
            return
        self.velocity -= self.friction * self.velocity * dt
