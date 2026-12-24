"""1-DOF inverted pendulum balance scenario."""

from __future__ import annotations

import math

import numpy as np

from body.morphology.body_config import BodyConfig
from body.morphology.joint import Joint
from body.sensors_actuators.actuator import Actuator
from body.sensors_actuators.observation import Action, Observation, VitalSigns
from body.sensors_actuators.sensor import Sensor
from body.homeostasis.regulator import Regulator
from body.sim_config import SimConfig
from world.physics import step_physics
from world.perturbations import Perturbations
from world.scenarios.base_scenario import BaseScenario


class Balance1DOF(BaseScenario):
    """1-DOF inverted pendulum balance scenario.

    The state vector is ``[theta (rad), omega (rad/s)]``.  A positive reward
    is given for staying near vertical; the episode ends when the pendulum
    falls past ±π/2 or homeostatic viability drops below the safe-stop
    threshold.

    Args:
        body_config: Robot morphology.  ``center_of_mass[0]`` is used as the
            pendulum mass; ``joints[0]`` is the single actuated joint.
        sim_config:  Simulation parameters (dt, gravity, noise_std, seed, …).

    Raises:
        ValueError: If ``body_config`` does not have at least one element in
            ``center_of_mass``, or if the extracted mass is non-positive.
    """

    # Default pendulum length used when it cannot be inferred from body_config.
    _DEFAULT_LENGTH: float = 1.0
    # Default viscous friction when not specified on the joint.
    _DEFAULT_FRICTION: float = 0.1

    def __init__(self, body_config: BodyConfig, sim_config: SimConfig) -> None:
        if len(body_config.center_of_mass) < 1:
            raise ValueError(
                "body_config.center_of_mass must have at least 1 element for Balance1DOF"
            )

        self._mass = body_config.center_of_mass[0]
        if self._mass <= 0:
            raise ValueError(f"mass must be > 0, got {self._mass}")

        # Use total_mass as pendulum length proxy if no link data available.
        self._length = self._DEFAULT_LENGTH

        self._body_config = body_config
        self._sim_config = sim_config

        self._joint: Joint = body_config.joints[0]
        self._actuator = Actuator(joint=self._joint)
        self._sensor = Sensor(
            joint=self._joint,
            attribute="position",
            noise_std=sim_config.noise_std,
            rng=np.random.default_rng(),
        )
        self._regulator = Regulator(safe_stop_threshold=sim_config.safe_stop_viability)
        self._perturbations = Perturbations(mode="stochastic", amplitude=0.0)

        self._state: np.ndarray = np.zeros(2)   # [theta, omega]
        self._t: int = 0
        self._rng: np.random.Generator = np.random.default_rng()

        # Initialise vitals so they are defined before the first step.
        self._vitals = VitalSigns(
            energy=1.0,
            temperature=0.0,
            mechanical_stress=0.0,
            integrity=1.0,
            viability=1.0,
        )

    # ------------------------------------------------------------------
    # BaseScenario interface
    # ------------------------------------------------------------------

    @property
    def n_joints(self) -> int:
        """Return the number of actuated joints (always 1 for this scenario)."""
        return 1

    def reset(self, seed: int | None = None) -> Observation:
        """Reset the scenario and return the first observation.

        Args:
            seed: Optional seed.  Falls back to ``sim_config.seed`` when
                ``None``.

        Returns:
            Initial :class:`Observation` at ``t = 0``.
        """
        resolved_seed = seed if seed is not None else self._sim_config.seed
        self._rng = np.random.default_rng(resolved_seed)

        self._sensor = Sensor(
            joint=self._joint,
            attribute="position",
            noise_std=self._sim_config.noise_std,
            rng=np.random.default_rng(resolved_seed),
        )

        init_pos = float(self._rng.uniform(-0.1, 0.1))
        self._joint.position = init_pos
        self._joint.velocity = 0.0

        self._state = np.array([self._joint.position, 0.0])

        # Reset vitals to full health.
        self._vitals = VitalSigns(
            energy=1.0,
            temperature=0.0,
            mechanical_stress=0.0,
            integrity=1.0,
            viability=1.0,
        )

        self._t = 0
        self._perturbations.reset()

        return self._make_observation(torque=0.0)

    def step(self, action: Action) -> tuple[Observation, float, bool, dict]:
        """Advance the scenario by one timestep.

        Args:
            action: Brain command; ``joint_torques[0]`` is the requested torque.

        Returns:
            ``(obs, reward, done, info)`` where info contains flags
            ``clamped``, ``safe_stop``, and ``contact_forces``.
        """
        torque = action.joint_torques[0]

        # Actuator enforces torque limits and locking.
        clamped_torque, was_clamped = self._actuator.apply(torque)
        clamped = was_clamped

        # Physics integration.
        if self._joint.locked:
            new_state = self._state.copy()
        else:
            friction = self._joint.friction
            new_state = step_physics(
                self._state,
                clamped_torque,
                self._sim_config.dt,
                self._sim_config.gravity,
                self._length,
                self._mass,
                friction,
            )

        # Write back to joint.
        self._joint.position = float(new_state[0])
        self._joint.velocity = float(new_state[1])

        # Clamp joint position to limits and re-sync state.
        self._joint.clamp_position()
        self._state[0] = self._joint.position
        self._state[1] = float(new_state[1])

        contact_forces = np.array([0.0])

        # Homeostasis update.
        self._vitals, _safe_stop = self._regulator.update(
            vitals=self._vitals,
            joint_torques=[clamped_torque],
            contact_forces=contact_forces.tolist(),
            dt=self._sim_config.dt,
        )

        # Build observation BEFORE incrementing _t.
        obs = self._make_observation(torque=clamped_torque)
        self._t += 1

        theta = self._state[0]
        omega = self._state[1]
        reward = -abs(theta) - 0.1 * abs(omega) - 0.01 * abs(clamped_torque)

        done = (abs(theta) > math.pi / 2) or (
            self._vitals.viability < self._sim_config.safe_stop_viability
        )
        safe_stop_flag = done and (
            self._vitals.viability < self._sim_config.safe_stop_viability
        )

        return (
            obs,
            reward,
            done,
            {
                "clamped": clamped,
                "safe_stop": safe_stop_flag,
                "contact_forces": contact_forces.tolist(),
            },
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_observation(self, torque: float) -> Observation:
        """Build an :class:`Observation` from the current scenario state.

        Args:
            torque: Last applied (clamped) torque in N·m.

        Returns:
            Fully populated :class:`Observation`.
        """
        noisy_pos = self._sensor.read()
        omega = float(self._state[1])

        return Observation(
            timestamp=self._t * self._sim_config.dt,
            joint_positions=[noisy_pos],
            joint_velocities=[omega],
            joint_torques=[torque],
            contact_forces=[0.0],
            proprioception={
                "sin_theta": float(np.sin(noisy_pos)),
                "cos_theta": float(np.cos(noisy_pos)),
            },
            vital_signs=self._vitals,
            symbolic_context={},
        )
