from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class VitalSigns(BaseModel):
    """Homeostasis state vector. All fields are in [0, 1]."""

    energy: float = Field(ge=0, le=1)
    temperature: float = Field(ge=0, le=1)
    mechanical_stress: float = Field(ge=0, le=1)
    integrity: float = Field(ge=0, le=1)
    viability: float = Field(ge=0, le=1)


class Observation(BaseModel):
    """Sensory snapshot delivered to the brain each step."""

    timestamp: float
    joint_positions: list[float]
    joint_velocities: list[float]
    joint_torques: list[float]
    contact_forces: list[float]
    proprioception: dict[str, float]
    vital_signs: VitalSigns
    symbolic_context: dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    """Command sent from the brain to the body."""

    joint_torques: list[float] = Field(min_length=1)
    mode: Literal["torque", "position", "velocity"] = "torque"
