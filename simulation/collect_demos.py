"""Reference teacher and reset demonstration collector for LIBERO.

Demonstrates staged object-relative motion (approach, descend, grasp, lift, transport,
lower, release, withdraw) using bounded Panda IK and FoundationPose/camera-estimated
object positions, then filters verified trajectories by success and recording quality.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from manicycle.data.dataset import TrajectoryRecord, recording_quality_ok
from simulation.libero_env import CAMERAS, LiberoJointEnv, LiberoObservation
from simulation.robot_ik import bounded_ik


@dataclass
class PickPlaceConfig:
    """Object-relative grasp and transfer geometry for a pick-and-place teacher program."""

    grasp_offset_world: tuple[float, float, float] = (0.0, -0.047, 0.038)
    grasp_yaw_rad: float = 0.0
    approach_clearance_m: float = 0.18
    transfer_clearance_m: float = 0.16
    approach_opening_m: float = 0.08
    release_opening_m: float = 0.08
    place_z_offset_m: float = 0.012
    image_size: int = 224


class PickPlaceTeacher:
    """Staged object-relative pick-and-place teacher and reset executor."""

    def __init__(
        self,
        env: LiberoJointEnv,
        pose_provider: Callable[[LiberoObservation], dict[str, np.ndarray]],
        config: PickPlaceConfig | None = None,
    ) -> None:
        self.env = env
        self.pose_provider = pose_provider
        self.config = config or PickPlaceConfig()
        self.rotation = Rotation.from_euler("z", self.config.grasp_yaw_rad).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        self._obs: LiberoObservation | None = None
        self._home_q: np.ndarray | None = None
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._times: list[float] = []
        self._rgb: list[np.ndarray] = []
        self._native_success = False

    def _record_and_step(self, target_action: np.ndarray) -> LiberoObservation:
        assert self._obs is not None
        before = self._obs
        frames = np.stack(
            [
                np.asarray(
                    Image.fromarray(before.rgb[cam]).resize((self.config.image_size, self.config.image_size)),
                    dtype=np.uint8,
                )
                for cam in CAMERAS
            ],
            axis=0,
        )
        next_obs, applied, success = self.env.step(target_action)
        self._states.append(before.state.astype(np.float32))
        self._actions.append(applied.astype(np.float32))
        self._times.append(before.time_s)
        self._rgb.append(frames)
        self._native_success = self._native_success or success
        self._obs = next_obs
        return next_obs

    def move_to(self, target_xyz: np.ndarray, jaw_m: float, *, max_steps: int = 250, tol_m: float = 0.005) -> None:
        assert self._obs is not None and self._home_q is not None
        xyz = np.asarray(target_xyz, dtype=np.float64)
        settled = 0
        for _ in range(max_steps):
            pos = self._obs.eef_pos
            rot = Rotation.from_quat(self._obs.eef_quat_xyzw).as_matrix()
            err_pos = xyz - pos
            err_rot = Rotation.from_matrix(self.rotation @ rot.T).as_rotvec()
            if np.linalg.norm(err_pos) < tol_m and np.linalg.norm(err_rot) < 0.07:
                settled += 1
                if settled >= 3:
                    return
            else:
                settled = 0
            twist = np.r_[np.clip(err_pos * 0.45, -0.012, 0.012), np.clip(err_rot * 0.35, -0.06, 0.06)]
            dq = bounded_ik(self._obs.robot_jacobian, twist, self._obs.state[:7], self._home_q)
            self._record_and_step(np.r_[self._obs.state[:7] + dq, jaw_m])
        raise RuntimeError(f"Motion timeout (remaining TCP error {np.linalg.norm(xyz - self._obs.eef_pos):.4f} m)")

    def hold(self, jaw_m: float, steps: int = 25) -> None:
        assert self._obs is not None
        q = self._obs.state[:7].copy()
        for _ in range(steps):
            self._record_and_step(np.r_[q, jaw_m])

    def run_episode(
        self,
        initial_id: int,
        *,
        source_object: str = "object",
        target_object: str = "target",
        destination_xyz: np.ndarray | None = None,
    ) -> tuple[TrajectoryRecord, np.ndarray]:
        """Execute a full pick-and-place episode (or reset when `destination_xyz` is provided)."""
        self._states.clear()
        self._actions.clear()
        self._times.clear()
        self._rgb.clear()
        self._native_success = False

        self._obs = self.env.reset(initial_id)
        self._home_q = self._obs.state[:7].copy()

        poses = self.pose_provider(self._obs)
        src_pos = np.asarray(poses[source_object], dtype=np.float64)
        if destination_xyz is None:
            dst_pos = np.asarray(poses[target_object], dtype=np.float64) + np.array([0.0, 0.0, self.config.place_z_offset_m])
        else:
            dst_pos = np.asarray(destination_xyz, dtype=np.float64)

        offset = np.asarray(self.config.grasp_offset_world, dtype=np.float64)
        grasp_xyz = src_pos + offset
        approach_xyz = np.array([grasp_xyz[0], grasp_xyz[1], max(src_pos[2] + self.config.approach_clearance_m, self._obs.eef_pos[2])])

        try:
            self.move_to(approach_xyz, self.config.approach_opening_m)
            self.move_to(grasp_xyz, self.config.approach_opening_m)
            self.hold(0.0, steps=35)
            self.move_to(grasp_xyz + np.array([0.0, 0.0, self.config.transfer_clearance_m]), 0.0)

            lifted_poses = self.pose_provider(self._obs)
            lifted_obj = np.asarray(lifted_poses[source_object], dtype=np.float64)
            in_hand_offset = lifted_obj - self._obs.eef_pos

            place_tcp = dst_pos - in_hand_offset
            transport_tcp = place_tcp + np.array([0.0, 0.0, self.config.transfer_clearance_m])
            transport_tcp[2] = max(transport_tcp[2], self._obs.eef_pos[2])

            self.move_to(transport_tcp, 0.0)
            self.move_to(place_tcp, 0.0, tol_m=0.004)
            self.hold(self.config.release_opening_m, steps=35)
            self.move_to(place_tcp + np.array([0.0, 0.0, self.config.transfer_clearance_m]), self.config.release_opening_m)
        except RuntimeError:
            pass

        record = TrajectoryRecord(
            episode_id=f"{self.env.suite}_t{self.env.task_index}_init{initial_id}",
            group_id=f"init_{initial_id}",
            states=np.asarray(self._states, dtype=np.float32),
            actions=np.asarray(self._actions, dtype=np.float32),
            timestamps_s=np.asarray(self._times, dtype=np.float64),
            task_success=self._native_success,
            start_condition={"initial_id": initial_id},
        )
        rgb = np.asarray(self._rgb, dtype=np.uint8)
        return record, rgb


def save_episode(output_dir: Path, record: TrajectoryRecord, rgb: np.ndarray) -> Path:
    """Save one collected trajectory and its admission metadata."""
    ep_dir = output_dir / record.episode_id
    ep_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ep_dir / "trajectory.npz",
        state=record.states,
        action=record.actions,
        time_s=record.timestamps_s,
    )
    np.savez_compressed(ep_dir / "rgb.npz", rgb=rgb)
    admitted = bool(record.task_success and recording_quality_ok(record))
    meta = {
        "episode_id": record.episode_id,
        "group_id": record.group_id,
        "steps": record.num_steps,
        "task_success": record.task_success,
        "quality_ok": recording_quality_ok(record),
        "admitted": admitted,
        "start_condition": record.start_condition,
    }
    (ep_dir / "episode.json").write_text(json.dumps(meta, indent=2) + "\n")
    return ep_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-index", type=int, default=8)
    parser.add_argument("--initial-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--object-body", required=True, help="MuJoCo body or FoundationPose key for source object")
    parser.add_argument("--target-body", required=True, help="MuJoCo body or FoundationPose key for destination")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with LiberoJointEnv(args.suite, args.task_index) as env:
        # In the full pipeline, replace this callback with FoundationPoseAdapter.track().
        def _pose_from_sim(_obs: LiberoObservation) -> dict[str, np.ndarray]:
            sim = env.env.sim
            return {
                "object": sim.data.body_xpos[sim.model.body_name2id(args.object_body)].copy(),
                "target": sim.data.body_xpos[sim.model.body_name2id(args.target_body)].copy(),
            }

        teacher = PickPlaceTeacher(env, _pose_from_sim)
        admitted_count = 0
        for init_id in args.initial_ids:
            record, rgb = teacher.run_episode(init_id)
            save_episode(args.output, record, rgb)
            admitted = record.task_success and recording_quality_ok(record)
            admitted_count += int(admitted)
            print(f"init={init_id} steps={record.num_steps} success={record.task_success} admitted={admitted}")
        print(f"Admitted {admitted_count}/{len(args.initial_ids)} verified demonstrations.")


if __name__ == "__main__":
    main()
