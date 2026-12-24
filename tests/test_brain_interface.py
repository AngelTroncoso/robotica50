"""Tests for DummyBrain (BrainAdapter)."""
from __future__ import annotations

import numpy as np
import pytest

from body.sensors_actuators.observation import Action, Observation, VitalSigns
from brain_interface.dummy_brain import DummyBrain


def _make_observation() -> Observation:
    vitals = VitalSigns(
        energy=1.0,
        temperature=0.0,
        mechanical_stress=0.0,
        integrity=1.0,
        viability=1.0,
    )
    return Observation(
        timestamp=0.0,
        joint_positions=[0.0],
        joint_velocities=[0.0],
        joint_torques=[0.0],
        contact_forces=[0.0],
        proprioception={"sin_theta": 0.0, "cos_theta": 1.0},
        vital_signs=vitals,
        symbolic_context={},
    )


# ---------------------------------------------------------------------------
# (a) decide() returns a valid action within limits
# ---------------------------------------------------------------------------

def test_dummy_brain_valid_action() -> None:
    """DummyBrain.decide() must produce one torque within the declared limits."""
    brain = DummyBrain([(-5.0, 5.0)], rng=np.random.default_rng(0))
    action = brain.decide()

    assert len(action.joint_torques) == 1
    assert -5.0 <= action.joint_torques[0] <= 5.0


# ---------------------------------------------------------------------------
# (b) perceive() accepts an optional symbolic_context kwarg
# ---------------------------------------------------------------------------

def test_symbolic_context_reaches_perceive() -> None:
    """DummyBrain.perceive() must accept symbolic_context without raising."""
    brain = DummyBrain([(-5.0, 5.0)], rng=np.random.default_rng(0))
    obs = _make_observation()

    # Must not raise
    brain.perceive(obs, symbolic_context={"goal": "balance"})

    # The observation should have been stored
    assert brain._last_obs is obs
