from __future__ import annotations

from body.sensors_actuators.observation import VitalSigns

# Module-level constants for homeostasis update equations.
alpha_e: float = 0.01    # energy drain per unit torque·dt
alpha_t: float = 0.005   # temperature rise per unit torque²·dt
beta_t: float = 0.02     # temperature cooling rate per unit temperature·dt
alpha_s: float = 0.1     # stress rise per unit contact force·dt
beta_s: float = 0.05     # stress recovery rate per unit stress·dt
alpha_i: float = 0.001   # integrity loss per unit max contact force (instantaneous)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


class Regulator:
    """Stateless homeostasis regulator.

    All state lives in VitalSigns. Regulator holds only the safe_stop threshold.
    """

    def __init__(self, safe_stop_threshold: float = 0.2) -> None:
        self._safe_stop_threshold = safe_stop_threshold

    def update(
        self,
        vitals: VitalSigns,
        joint_torques: list[float],
        contact_forces: list[float],
        dt: float,
    ) -> tuple[VitalSigns, bool]:
        """Advance homeostasis by one timestep.

        Args:
            vitals: Current vital signs.
            joint_torques: List of applied torques (N·m).
            contact_forces: List of contact force magnitudes (N).
            dt: Timestep in seconds.

        Returns:
            (updated_vitals, safe_stop_triggered)
            safe_stop_triggered is True when the new viability < safe_stop_threshold.
        """
        sum_abs_torque = sum(abs(tau) for tau in joint_torques)
        sum_torque_sq = sum(tau ** 2 for tau in joint_torques)
        sum_contact = sum(contact_forces)
        max_contact = max(contact_forces, default=0.0)

        # Energy: decreases with torque effort
        energy = _clamp(
            vitals.energy - alpha_e * sum_abs_torque * dt
        )

        # Temperature: rises with torque squared, cools passively
        temperature = _clamp(
            vitals.temperature
            + alpha_t * sum_torque_sq * dt
            - beta_t * vitals.temperature * dt
        )

        # Mechanical stress: rises with contact forces, recovers passively
        mechanical_stress = _clamp(
            vitals.mechanical_stress
            + alpha_s * sum_contact * dt
            - beta_s * vitals.mechanical_stress * dt
        )

        # Integrity: instantaneous, non-recoverable impact damage
        integrity = _clamp(
            vitals.integrity - alpha_i * max_contact
        )

        # Viability: weighted sum of subsystem health
        viability = _clamp(
            0.4 * energy
            + 0.2 * (1.0 - temperature)
            + 0.2 * (1.0 - mechanical_stress)
            + 0.2 * integrity
        )

        new_vitals = VitalSigns(
            energy=energy,
            temperature=temperature,
            mechanical_stress=mechanical_stress,
            integrity=integrity,
            viability=viability,
        )
        safe_stop = viability < self._safe_stop_threshold
        return new_vitals, safe_stop
