from __future__ import annotations

from body.morphology.joint import Joint


class Actuator:
    """Applies a desired torque to a Joint, respecting torque limits and locking.

    apply() clamps desired_torque to [-torque_max, +torque_max], writes the
    clamped value to joint.torque, and returns (clamped_torque, was_clamped).

    Locked joint semantics: if joint.locked is True, apply() sets torque to 0.0
    and returns (0.0, False). was_clamped reflects torque-limit clamping only —
    not joint locking — so a locked joint always returns False for was_clamped
    even when a large torque was requested.
    """

    def __init__(self, joint: Joint) -> None:
        self._joint = joint

    def apply(self, desired_torque: float) -> tuple[float, bool]:
        """Apply desired_torque to the joint.

        Returns:
            (clamped_torque, was_clamped)
            was_clamped is True iff abs(desired_torque) > joint.torque_max.
            For a locked joint, always returns (0.0, False).
        """
        if self._joint.locked:
            self._joint.torque = 0.0
            return 0.0, False

        limit = self._joint.torque_max
        was_clamped = abs(desired_torque) > limit
        clamped = max(-limit, min(limit, desired_torque))
        self._joint.torque = clamped
        return clamped, was_clamped
