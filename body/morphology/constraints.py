from __future__ import annotations

import copy

from body.morphology.body_config import BodyConfig
from body.morphology.joint import Joint
from body.sim_config import SimConfig


def lock_joint(config: BodyConfig, name: str) -> BodyConfig:
    """Return a new BodyConfig with the named joint locked.

    Raises ValueError if name is not found. Does not mutate the input.
    """
    joints = [copy.copy(j) for j in config.joints]
    for j in joints:
        if j.name == name:
            j.locked = True
            return BodyConfig(
                joints=joints,
                total_mass=config.total_mass,
                center_of_mass=list(config.center_of_mass),
            )
    raise ValueError(f"Joint '{name}' not found in BodyConfig")


def unlock_joint(config: BodyConfig, name: str) -> BodyConfig:
    """Return a new BodyConfig with the named joint unlocked.

    Raises ValueError if name is not found. Does not mutate the input.
    """
    joints = [copy.copy(j) for j in config.joints]
    for j in joints:
        if j.name == name:
            j.locked = False
            return BodyConfig(
                joints=joints,
                total_mass=config.total_mass,
                center_of_mass=list(config.center_of_mass),
            )
    raise ValueError(f"Joint '{name}' not found in BodyConfig")


def set_gravity(sim_config: SimConfig, gravity: float) -> SimConfig:
    """Return a new SimConfig with gravity replaced. Does not mutate the input."""
    return sim_config.model_copy(update={"gravity": gravity})
