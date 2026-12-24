"""Tests for Joint morphology: clamping and locking behaviour."""
from __future__ import annotations

import pytest

from body.morphology.joint import Joint
from body.morphology.body_config import BodyConfig
from body.sim_config import SimConfig
from body.sensors_actuators.observation import Action
from world.scenarios.balance_1dof import Balance1DOF


def _make_joint(
    *,
    limits: tuple[float, float] = (-1.0, 1.0),
    torque_max: float = 10.0,
    friction: float = 0.1,
    inertia: float = 1.0,
) -> Joint:
    return Joint(
        name="joint0",
        position=0.0,
        velocity=0.0,
        torque=0.0,
        limits=limits,
        torque_max=torque_max,
        friction=friction,
        inertia=inertia,
    )


def _make_scenario() -> tuple[Balance1DOF, SimConfig]:
    joint = _make_joint()
    body_config = BodyConfig(
        joints=[joint],
        total_mass=1.0,
        center_of_mass=[0.5, 0.0, 0.0],
    )
    sim_config = SimConfig(dt=0.02, seed=0)
    scenario = Balance1DOF(body_config=body_config, sim_config=sim_config)
    return scenario, sim_config


# ---------------------------------------------------------------------------
# (a) Clamp to upper limit
# ---------------------------------------------------------------------------

def test_clamp_position() -> None:
    """Joint.clamp_position() brings position above max down to max."""
    joint = _make_joint(limits=(-1.0, 1.0))
    joint.position = 2.0
    joint.clamp_position()
    assert joint.position == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# (b) Clamp to lower limit
# ---------------------------------------------------------------------------

def test_clamp_position_low() -> None:
    """Joint.clamp_position() brings position below min up to min."""
    joint = _make_joint(limits=(-1.0, 1.0))
    joint.position = -2.0
    joint.clamp_position()
    assert joint.position == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# (c) Locked joint — direct position write is ignored by clamp / actuator
# ---------------------------------------------------------------------------

def test_locked_joint_no_movement() -> None:
    """A locked joint's position is unchanged by clamp_position and apply_friction."""
    joint = _make_joint()
    joint.position = 0.5
    joint.locked = True
    # Attempting to move via physics helpers should have no effect
    joint.clamp_position()
    assert joint.position == pytest.approx(0.5)
    joint.apply_friction(dt=0.02)
    assert joint.position == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# (d) Locked joint through scenario step
# ---------------------------------------------------------------------------

def test_locked_joint_through_scenario_step() -> None:
    """After locking the joint, a nonzero torque action must not change its true position.

    The sensor adds noise on every read, so we compare the underlying joint.position
    (the true physical state) rather than the noisy observation value.
    """
    scenario, _ = _make_scenario()
    initial_obs = scenario.reset(seed=0)

    # Capture the true joint position (before noise) right after reset.
    true_pos_after_reset = scenario._joint.position

    # Lock the joint
    scenario._joint.locked = True

    action = Action(joint_torques=[5.0])
    _obs, _reward, _done, _info = scenario.step(action)

    # The true physical position must be unchanged
    assert scenario._joint.position == pytest.approx(true_pos_after_reset, abs=1e-9)
