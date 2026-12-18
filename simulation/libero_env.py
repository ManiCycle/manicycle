"""Clean single-process LIBERO joint-position environment wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

CAMERAS = ("agentview", "robot0_eye_in_hand")
CONTROL_HZ = 20
CONTROL_DT_S = 1.0 / CONTROL_HZ
MAX_JAW_OPENING_M = 0.08


def joint_and_jaw(obs: dict[str, Any]) -> np.ndarray:
    """Extract 8D proprioception: 7 joint positions (rad) + physical jaw opening (m)."""
    return np.r_[obs["robot0_joint_pos"], np.sum(np.abs(obs["robot0_gripper_qpos"]))].astype(np.float64)


def to_libero_joint_action(command: np.ndarray, state: np.ndarray, *, max_delta_rad: float = 0.04) -> np.ndarray:
    """Convert an 8D absolute target `[q_1..q_7, opening_m]` to LIBERO's JOINT_POSITION controller input."""
    action = np.asarray(command, dtype=np.float64)
    if action.shape != (8,) or not np.isfinite(action).all():
        raise ValueError("Expected finite 8D joint + jaw opening target")
    opening = float(np.clip(action[7], 0.0, MAX_JAW_OPENING_M))
    delta = np.clip(action[:7] - state[:7], -max_delta_rad, max_delta_rad)
    grip_cmd = np.clip((state[7] - opening) / 0.01, -1.0, 1.0)
    return np.r_[delta / 0.05, grip_cmd]


@dataclass
class LiberoObservation:
    """Single-step robot and camera observation returned by LiberoJointEnv."""

    step: int
    time_s: float
    state: np.ndarray                      # (8,) [qpos_7, jaw_opening_m]
    eef_pos: np.ndarray                    # (3,)
    eef_quat_xyzw: np.ndarray              # (4,)
    robot_jacobian: np.ndarray             # (6, 7)
    rgb: dict[str, np.ndarray]             # camera -> (H, W, 3) uint8 (top-down raster)
    depth_m: np.ndarray | None             # (H, W) float32 for agentview
    calibration: dict[str, dict[str, np.ndarray]]


class LiberoJointEnv:
    """Direct joint-position LIBERO wrapper for teacher collection and ACT evaluation."""

    def __init__(
        self,
        suite: str,
        task_index: int,
        *,
        render_size: int = 384,
        horizon: int = 600,
    ) -> None:
        from libero.libero import benchmark
        from libero.libero.envs.env_wrapper import OffScreenRenderEnv
        from robosuite.utils import camera_utils

        self._camera_utils = camera_utils
        self.suite = suite
        self.task_index = int(task_index)
        self.render_size = int(render_size)
        self.horizon = int(horizon)

        self._bench = benchmark.get_benchmark_dict()[suite]()
        self.task = self._bench.get_task(self.task_index)
        self.init_states = self._bench.get_task_init_states(self.task_index)
        self.env = OffScreenRenderEnv(
            bddl_file_name=self._bench.get_task_bddl_file_path(self.task_index),
            controller="JOINT_POSITION",
            control_freq=CONTROL_HZ,
            horizon=self.horizon + 100,
            ignore_done=True,
            hard_reset=False,
            camera_heights=self.render_size,
            camera_widths=self.render_size,
            camera_depths=True,
            camera_segmentations=None,
        )
        self.robot = self.env.robots[0]
        self._obs: dict[str, Any] = {}
        self.tick = 0

    @property
    def language(self) -> str:
        return str(self.task.language)

    def reset(self, initial_id: int = 0, *, settle_steps: int = 10) -> LiberoObservation:
        """Reset to a LIBERO initial state and settle the scene."""
        self.env.seed(int(initial_id))
        self.env.reset()
        init_state = self.init_states[int(initial_id) % len(self.init_states)]
        self._obs = self.env.set_init_state(init_state)
        for _ in range(settle_steps):
            self._obs, _, _, _ = self.env.step(np.r_[np.zeros(7), -1.0])
        self.tick = 0
        return self.observe()

    def step(self, target_action: np.ndarray) -> tuple[LiberoObservation, np.ndarray, bool]:
        """Step the robot toward an 8D joint/jaw target and return `(obs, applied_action, native_success)`."""
        state = joint_and_jaw(self._obs)
        native_cmd = to_libero_joint_action(target_action, state)
        self._obs, _, _, _ = self.env.step(native_cmd)
        applied = np.r_[self.robot.controller.goal_qpos, float(np.clip(target_action[7], 0.0, MAX_JAW_OPENING_M))]
        self.tick += 1
        success = bool(self.env.check_success())
        return self.observe(), applied, success

    def observe(self) -> LiberoObservation:
        self.robot.controller.update(force=True)
        ctrl = self.robot.controller
        rgb: dict[str, np.ndarray] = {}
        calibration: dict[str, dict[str, np.ndarray]] = {}
        depth_m: np.ndarray | None = None
        for cam in CAMERAS:
            # Flip robosuite's bottom-up OpenGL raster to standard top-down RGB/depth
            rgb[cam] = np.ascontiguousarray(self._obs[f"{cam}_image"][::-1])
            if cam == "agentview" and f"{cam}_depth" in self._obs:
                depth = self._camera_utils.get_real_depth_map(self.env.sim, self._obs[f"{cam}_depth"])[::-1].squeeze()
                depth_m = depth.astype(np.float32)
            calibration[cam] = {
                "K": self._camera_utils.get_camera_intrinsic_matrix(
                    self.env.sim, cam, self.render_size, self.render_size
                ),
                "T_world_camera": self._camera_utils.get_camera_extrinsic_matrix(self.env.sim, cam),
            }
        return LiberoObservation(
            step=self.tick,
            time_s=self.tick * CONTROL_DT_S,
            state=joint_and_jaw(self._obs),
            eef_pos=np.asarray(self._obs["robot0_eef_pos"], dtype=np.float64),
            eef_quat_xyzw=np.asarray(self._obs["robot0_eef_quat"], dtype=np.float64),
            robot_jacobian=np.vstack([ctrl.J_pos, ctrl.J_ori]).astype(np.float64),
            rgb=rgb,
            depth_m=depth_m,
            calibration=calibration,
        )

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> LiberoJointEnv:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
