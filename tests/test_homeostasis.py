"""Tests for the homeostasis Regulator."""
from __future__ import annotations

import numpy as np
import pytest

from body.homeostasis.regulator import Regulator
from body.sensors_actuators.observation import VitalSigns
from body.sim_config import SimConfig


def _initial_vitals() -> VitalSigns:
    return VitalSigns(
        energy=1.0,
        temperature=0.0,
        mechanical_stress=0.0,
        integrity=1.0,
        viability=1.0,
    )


def _run_regulator(
    regulator: Regulator,
    torque: float,
    dt: float,
    n_steps: int,
) -> VitalSigns:
    vitals = _initial_vitals()
    for _ in range(n_steps):
        vitals, _ = regulator.update(
            vitals=vitals,
            joint_torques=[torque],
            contact_forces=[0.0],
            dt=dt,
        )
    return vitals


# ---------------------------------------------------------------------------
# (a) Viability decreases under extreme torques
# ---------------------------------------------------------------------------

def test_viability_decreases_under_extreme_torques() -> None:
    """200 steps with torque=100.0 must bring viability below 0.5."""
    sim_config = SimConfig(dt=0.02)
    regulator = Regulator(safe_stop_threshold=sim_config.safe_stop_viability)

    final_vitals = _run_regulator(regulator, torque=100.0, dt=sim_config.dt, n_steps=200)

    assert final_vitals.viability < 0.5, (
        f"Expected viability < 0.5 after 200 steps with torque=100.0, "
        f"got {final_vitals.viability}"
    )


# ---------------------------------------------------------------------------
# (b) Safe-stop triggered
# ---------------------------------------------------------------------------

def test_safe_stop_triggered() -> None:
    """After enough combined stress (torque + contact forces), viability drops below
    safe_stop_viability and the regulator signals safe_stop.

    With torque=100 alone, energy drains to 0 and temperature maxes out but
    integrity stays at 1.0 (no contact forces) so the viability floor is ~0.4.
    Adding large contact forces depletes integrity and raises mechanical_stress,
    which allows viability to cross the 0.2 threshold.
    """
    sim_config = SimConfig(dt=0.02)
    regulator = Regulator(safe_stop_threshold=sim_config.safe_stop_viability)

    vitals = _initial_vitals()
    safe_stop_seen = False
    # Use a large contact force (100 N) alongside the torque so integrity and
    # mechanical_stress both degrade, pushing viability below 0.2.
    for _ in range(500):
        vitals, safe_stop = regulator.update(
            vitals=vitals,
            joint_torques=[100.0],
            contact_forces=[100.0],
            dt=sim_config.dt,
        )
        if safe_stop:
            safe_stop_seen = True
            break

    assert safe_stop_seen, (
        f"Expected safe_stop to trigger within 500 steps; "
        f"final viability={vitals.viability}, threshold={sim_config.safe_stop_viability}"
    )
