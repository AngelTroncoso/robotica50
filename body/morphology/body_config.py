from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator

from body.morphology.joint import Joint


class BodyConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    joints: list[Joint]
    total_mass: float          # kg
    center_of_mass: list[float]  # [x, y, z] metres; [length/2] for 1-DOF

    @field_validator("joints")
    @classmethod
    def joints_non_empty(cls, v: list) -> list:
        if len(v) == 0:
            raise ValueError("joints list must not be empty")
        return v

    @field_validator("total_mass")
    @classmethod
    def total_mass_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"total_mass must be > 0, got {v}")
        return v
