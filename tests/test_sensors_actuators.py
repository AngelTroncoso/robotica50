"""Tests for Sensor noise and Actuator clamping."""
from __future__ import annotations

import numpy as np
import pytest

from body.morphology.joint import Joint
from body.sensors_actuators.sensor import Sensor
from body.sensors_actuators.actuator import Actuator


def _make_joint(torque_max: float = 5.0) -> Joint:
    return Joint(
        name="joint0",
        position=0.0,
        velocity=0.0,
        torque=0.0,
        limits=(-3.14, 3.14),
        torque_max=torque_max,
        friction=0.1,
        inertia=1.0,
    )


# ---------------------------------------------------------------------------
# (a) Sensor noise statistics
# ---------------------------------------------------------------------------

def test_sensor_noise_statistics() -> None:
    """10 000 noisy reads must have |mean - 1.0| < 0.01 and |std - 0.05| < 0.005."""
    joint = _make_joint()
    joint.position = 1.0
    rng = np.random.default_rng(0)
    sensor = Sensor(joint=joint, attribute="position", noise_std=0.05, rng=rng)

    readings = [sensor.read() for _ in range(10_000)]
    mean = float(np.mean(readings))
    std = float(np.std(readings))

    assert abs(mean - 1.0) < 0.01, f"Mean too far from 1.0: {mean}"
    assert abs(std - 0.05) < 0.005, f"Std too far from 0.05: {std}"


# ---------------------------------------------------------------------------
# (b) Actuator clamps above torque_max
# ---------------------------------------------------------------------------

def test_actuator_clamping() -> None:
    """Requesting torque 10.0 on a joint with torque_max=5.0 should return 5.0."""
    joint = _make_joint(torque_max=5.0)
    actuator = Actuator(joint=joint)

    clamped, was_clamped = actuator.apply(10.0)

    assert clamped == pytest.approx(5.0)
    assert was_clamped is True


# ---------------------------------------------------------------------------
# (c) Actuator does not clamp when within limit
# ---------------------------------------------------------------------------

def test_actuator_no_clamp() -> None:
    """Requesting torque 3.0 on a joint with torque_max=5.0 should return 3.0 unchanged."""
    joint = _make_joint(torque_max=5.0)
    actuator = Actuator(joint=joint)

    result, was_clamped = actuator.apply(3.0)

    assert result == pytest.approx(3.0)
    assert was_clamped is False
