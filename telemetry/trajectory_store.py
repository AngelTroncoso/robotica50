"""In-memory store for trajectory vectors with novelty computation."""
from __future__ import annotations
import numpy as np


class TrajectoryStore:
    """Stores flat state vectors per step and computes step-to-step novelty."""

    def __init__(self) -> None:
        self._vectors: list[np.ndarray] = []

    def add(self, joint_positions: list[float], joint_velocities: list[float], joint_torques: list[float], contact_forces: list[float]) -> None:
        """Append a flat vector of [positions, velocities, torques, contact_forces]."""
        vec = np.array(joint_positions + joint_velocities + joint_torques + contact_forces, dtype=float)
        self._vectors.append(vec)

    def novelty(self) -> list[float]:
        """Return L2 norms between consecutive trajectory vectors."""
        if len(self._vectors) < 2:
            return []
        return [
            float(np.linalg.norm(self._vectors[i + 1] - self._vectors[i]))
            for i in range(len(self._vectors) - 1)
        ]

    def reset(self) -> None:
        """Clear all stored vectors."""
        self._vectors.clear()
