"""Joint-space wrapper around LeRobot's SO-101 follower arm."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from pathlib import Path

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


class SO101:
    """Control a calibrated SO-101 follower. Body joints are in degrees; gripper is 0-100."""

    def __init__(
        self,
        port: str,
        *,
        robot_id: str,
        calibration_dir: Path | None = None,
        max_step: float = 5.0,
    ) -> None:
        if not isfinite(max_step) or max_step <= 0:
            raise ValueError("max_step must be finite and positive")
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self._robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                calibration_dir=calibration_dir,
                use_degrees=True,
                max_relative_target=float(max_step),
                disable_torque_on_disconnect=True,
            )
        )

    def connect(self) -> None:
        if self._robot.is_connected:
            raise RuntimeError("Follower is already connected")
        if set(self._robot.calibration) != set(JOINTS):
            raise RuntimeError(f"Run LeRobot calibration first for {self._robot.calibration_fpath}")
        try:
            self._robot.bus.connect()
            if not self._robot.is_calibrated:
                raise RuntimeError("Motor calibration differs from saved LeRobot calibration")
            self._robot.configure()
        except BaseException:
            if self._robot.is_connected:
                self._robot.disconnect()
            raise

    def read(self) -> dict[str, float]:
        obs = self._robot.get_observation()
        return {joint: float(obs[f"{joint}.pos"]) for joint in JOINTS}

    def move(self, targets: Mapping[str, float]) -> dict[str, float]:
        """Send one bounded joint-position command and return the applied setpoints."""
        if not targets or set(targets) - set(JOINTS):
            raise ValueError(f"Expected one or more joint names from {JOINTS}")
        action = {}
        for joint, value in targets.items():
            lower, upper = self._position_limits(joint)
            if not isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{joint} target {value} outside [{lower:.2f}, {upper:.2f}]")
            action[f"{joint}.pos"] = float(value)
        sent = self._robot.send_action(action)
        return {key.removesuffix(".pos"): float(value) for key, value in sent.items()}

    def _position_limits(self, joint: str) -> tuple[float, float]:
        if joint == "gripper":
            return 0.0, 100.0
        cal = self._robot.calibration[joint]
        model = self._robot.bus.motors[joint].model
        ticks_per_turn = self._robot.bus.model_resolution_table[model] - 1
        half_range = (cal.range_max - cal.range_min) * 180.0 / ticks_per_turn
        return -half_range, half_range

    def disconnect(self) -> None:
        if self._robot.is_connected:
            self._robot.disconnect()

    def __enter__(self) -> SO101:
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.disconnect()
