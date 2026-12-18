"""Minimal physical hardware safety guard for SO-101 deployment.

Checks only physical invariants: finite action targets, calibrated joint soft limits,
and motor overcurrent protection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

BODY_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


@dataclass(frozen=True)
class HardwareLimits:
    """Physical soft limits and motor current thresholds for SO-101."""

    lower_limits: tuple[float, ...] = (-120.0, -90.0, -120.0, -110.0, -150.0, 0.0)
    upper_limits: tuple[float, ...] = (120.0, 90.0, 120.0, 110.0, 150.0, 100.0)
    max_body_current: float = 300.0
    max_gripper_current: float = 70.0


class HardwareGuard:
    """Validates proposed 6D SO-101 actions and measured motor currents."""

    def __init__(self, limits: HardwareLimits | None = None) -> None:
        self.limits = limits or HardwareLimits()
        self.lo = np.asarray(self.limits.lower_limits, dtype=np.float64)
        self.hi = np.asarray(self.limits.upper_limits, dtype=np.float64)

    def check_action(self, action: np.ndarray) -> None:
        arr = np.asarray(action, dtype=np.float64)
        if arr.shape != (6,) or not np.isfinite(arr).all():
            raise ValueError("Proposed SO-101 action must be a finite 6D vector")
        if not (np.all(arr >= self.lo) and np.all(arr <= self.hi)):
            raise ValueError(f"Action {np.round(arr, 2).tolist()} violates joint soft limits")

    def check_currents(self, currents: Mapping[str, float]) -> None:
        for joint in BODY_JOINTS:
            if joint in currents and abs(float(currents[joint])) >= self.limits.max_body_current:
                raise RuntimeError(f"Overcurrent on {joint}: {currents[joint]}")
        if "gripper" in currents and abs(float(currents["gripper"])) >= self.limits.max_gripper_current:
            raise RuntimeError(f"Overcurrent on gripper: {currents['gripper']}")
