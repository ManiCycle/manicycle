"""FoundationPose 6D object pose adapter and frame-transform helpers.

Computes workstation-frame object poses as:
    ^W T_O = ^W T_C @ ^C T_O
where W is the workstation/world frame, C is the camera frame, and O is the object frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from typing import Any

import numpy as np


def normalize_se3(transform: np.ndarray) -> np.ndarray:
    """Project an estimated 4x4 pose matrix onto SE(3) via SVD."""
    mat = np.asarray(transform, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError("Expected a finite 4x4 homogeneous transform")
    u, _, vt = np.linalg.svd(mat[:3, :3])
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1.0
        rot = u @ vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = mat[:3, 3]
    return out


def camera_to_world_pose(T_world_camera: np.ndarray, T_camera_object: np.ndarray) -> np.ndarray:
    """Transform an object pose from camera frame C into workstation frame W: ^W T_O = ^W T_C ^C T_O."""
    return normalize_se3(np.asarray(T_world_camera, dtype=np.float64) @ np.asarray(T_camera_object, dtype=np.float64))


@dataclass(frozen=True)
class ObjectSpec:
    """Metric mesh specification for a tracked manipulation object."""

    name: str
    mesh_path: Path
    mesh_scale_m: float = 1.0


@dataclass(frozen=True)
class RGBDFrame:
    """Timestamped RGB-D observation with pinhole intrinsics."""

    sequence: int
    timestamp_s: float
    rgb: np.ndarray        # (H, W, 3) uint8
    depth_m: np.ndarray    # (H, W) float32 in metres
    K: np.ndarray          # (3, 3) camera intrinsic matrix


@dataclass(frozen=True)
class PoseEstimate:
    """Estimated 6D pose of a tracked object in camera and workstation frames."""

    name: str
    timestamp_s: float
    T_camera_object: np.ndarray
    T_world_object: np.ndarray
    valid: bool = True

    @property
    def position_world(self) -> np.ndarray:
        return self.T_world_object[:3, 3].copy()


class FoundationPoseAdapter:
    """Lightweight lazy wrapper around an external FoundationPose installation."""

    def __init__(self, vendor_dir: str | Path, *, debug_dir: str | Path | None = None) -> None:
        self.vendor_dir = Path(vendor_dir).resolve()
        self.debug_dir = None if debug_dir is None else Path(debug_dir)
        self._runtime: tuple[Any, Any, Any, Any] | None = None
        self._estimators: dict[str, Any] = {}

    def _get_estimator(self, spec: ObjectSpec) -> Any:
        if spec.name in self._estimators:
            return self._estimators[spec.name]
        import torch
        import trimesh

        if not torch.cuda.is_available():
            raise RuntimeError("FoundationPose requires a CUDA GPU")
        if self._runtime is None:
            if not (self.vendor_dir / "estimater.py").is_file():
                raise FileNotFoundError(f"FoundationPose estimater.py not found under {self.vendor_dir}")
            if str(self.vendor_dir) not in sys.path:
                sys.path.insert(0, str(self.vendor_dir))
            module = importlib.import_module("estimater")
            import nvdiffrast.torch as dr

            self._runtime = (
                module,
                module.ScorePredictor(),
                module.PoseRefinePredictor(),
                dr.RasterizeCudaContext(),
            )
        module, scorer, refiner, glctx = self._runtime
        mesh = trimesh.load(spec.mesh_path, force="mesh", process=False)
        if spec.mesh_scale_m != 1.0:
            mesh.apply_scale(spec.mesh_scale_m)
        out_dir = str((self.debug_dir / spec.name) if self.debug_dir is not None else Path("/tmp/fp_debug") / spec.name)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        estimator = module.FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            glctx=glctx,
            debug=0,
            debug_dir=out_dir,
        )
        self._estimators[spec.name] = estimator
        return estimator

    def register(
        self,
        spec: ObjectSpec,
        frame: RGBDFrame,
        mask: np.ndarray,
        T_world_camera: np.ndarray,
        *,
        iterations: int = 5,
    ) -> PoseEstimate:
        """Initialize 6D pose tracking from an RGB-D frame and binary instance mask."""
        estimator = self._get_estimator(spec)
        estimator.pose_last = None
        pose_cam = estimator.register(
            K=frame.K,
            rgb=frame.rgb,
            depth=frame.depth_m,
            ob_mask=mask.astype(bool),
            iteration=iterations,
        )
        pose_cam = normalize_se3(pose_cam)
        pose_world = camera_to_world_pose(T_world_camera, pose_cam)
        return PoseEstimate(
            name=spec.name,
            timestamp_s=frame.timestamp_s,
            T_camera_object=pose_cam,
            T_world_object=pose_world,
            valid=True,
        )

    def track(
        self,
        spec: ObjectSpec,
        frame: RGBDFrame,
        T_world_camera: np.ndarray,
        *,
        iterations: int = 2,
    ) -> PoseEstimate:
        """Update an initialized object pose on a subsequent RGB-D frame."""
        estimator = self._get_estimator(spec)
        pose_cam = estimator.track_one(
            rgb=frame.rgb,
            depth=frame.depth_m,
            K=frame.K,
            iteration=iterations,
        )
        pose_cam = normalize_se3(pose_cam)
        pose_world = camera_to_world_pose(T_world_camera, pose_cam)
        return PoseEstimate(
            name=spec.name,
            timestamp_s=frame.timestamp_s,
            T_camera_object=pose_cam,
            T_world_object=pose_world,
            valid=True,
        )

    def reset(self, name: str | None = None) -> None:
        if name is None:
            for estimator in self._estimators.values():
                estimator.pose_last = None
        elif name in self._estimators:
            self._estimators[name].pose_last = None
