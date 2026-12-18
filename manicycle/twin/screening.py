"""Digital twin geometry and pre-deployment trajectory clearance screening.

Before deploying task and reset programs on hardware, ManiCycle checks proposed
single-arm and bimanual trajectories for:
  - clearance above the tabletop plane,
  - clearance against static obstacles (cameras, fixtures, mounts),
  - inter-arm clearance for bimanual motions such as cup handover, and
  - nominal + perturbed start layouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class BoxObstacle:
    """Axis-aligned obstacle volume in workstation coordinates (metres)."""

    name: str
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]

    def distance_to_point(self, point: np.ndarray) -> float:
        p = np.asarray(point, dtype=np.float64)
        lo = np.asarray(self.min_xyz, dtype=np.float64)
        hi = np.asarray(self.max_xyz, dtype=np.float64)
        clamped = np.clip(p, lo, hi)
        return float(np.linalg.norm(p - clamped))


@dataclass(frozen=True)
class ClearanceReport:
    """Outcome of screening one trajectory (or bimanual trajectory pair) in the digital twin."""

    passed: bool
    min_table_clearance_m: float
    min_obstacle_clearance_m: float
    min_inter_arm_clearance_m: float | None
    violations: tuple[str, ...] = ()


def segment_distance(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> float:
    """Minimum Euclidean distance between 3D line segments [p0, p1] and [q0, q1]."""
    u = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    v = np.asarray(q1, dtype=np.float64) - np.asarray(q0, dtype=np.float64)
    w = np.asarray(p0, dtype=np.float64) - np.asarray(q0, dtype=np.float64)
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b

    if denom < 1e-12:
        s = 0.0
        t = np.clip(e / c, 0.0, 1.0) if c > 1e-12 else 0.0
    else:
        s = np.clip((b * e - c * d) / denom, 0.0, 1.0)
        t = (b * s + e) / c if c > 1e-12 else 0.0
        if t < 0.0:
            t = 0.0
            s = np.clip(-d / a, 0.0, 1.0) if a > 1e-12 else 0.0
        elif t > 1.0:
            t = 1.0
            s = np.clip((b - d) / a, 0.0, 1.0) if a > 1e-12 else 0.0

    closest_p = np.asarray(p0, dtype=np.float64) + s * u
    closest_q = np.asarray(q0, dtype=np.float64) + t * v
    return float(np.linalg.norm(closest_p - closest_q))


@dataclass
class WorkstationTwin:
    """Geometric workstation digital twin for screening task and reset trajectories."""

    table_z_m: float = 0.0
    min_table_clearance_m: float = 0.015
    min_obstacle_clearance_m: float = 0.025
    min_inter_arm_clearance_m: float = 0.050
    link_radius_m: float = 0.035
    obstacles: list[BoxObstacle] = field(default_factory=list)

    def check_trajectory(
        self,
        left_points: np.ndarray,
        right_points: np.ndarray | None = None,
    ) -> ClearanceReport:
        """Screen sampled 3D keypoints along one arm (or both arms) for clearance violations.

        Args:
            left_points: Sampled 3D points of shape `(T, 3)` or `(T, L, 3)` for the active arm.
            right_points: Optional second-arm points of matching time length `T` for bimanual checks.
        """
        left = np.asarray(left_points, dtype=np.float64)
        if left.ndim == 2:
            left = left[:, None, :]
        if left.ndim != 3 or left.shape[-1] != 3:
            raise ValueError("left_points must have shape (T, 3) or (T, L, 3)")

        all_arms = [left]
        right = None
        if right_points is not None:
            right = np.asarray(right_points, dtype=np.float64)
            if right.ndim == 2:
                right = right[:, None, :]
            if right.ndim != 3 or right.shape[-1] != 3 or right.shape[0] != left.shape[0]:
                raise ValueError("right_points must have shape (T, 3) or (T, L, 3) with matching T")
            all_arms.append(right)

        violations: list[str] = []

        # 1. Tabletop clearance
        min_table = min(float(np.min(arm[..., 2] - self.table_z_m - self.link_radius_m)) for arm in all_arms)
        if min_table < self.min_table_clearance_m:
            violations.append(
                f"table_clearance ({min_table:.4f}m < {self.min_table_clearance_m:.4f}m)"
            )

        # 2. Static obstacles (cameras, fixtures, mounts)
        min_obs = float("inf")
        for obs in self.obstacles:
            for arm in all_arms:
                for pt in arm.reshape(-1, 3):
                    clearance = obs.distance_to_point(pt) - self.link_radius_m
                    if clearance < min_obs:
                        min_obs = clearance
            if min_obs < self.min_obstacle_clearance_m:
                violations.append(
                    f"obstacle:{obs.name} ({min_obs:.4f}m < {self.min_obstacle_clearance_m:.4f}m)"
                )

        # 3. Inter-arm clearance for bimanual trajectories (e.g., cup handover)
        min_inter: float | None = None
        if right is not None:
            min_inter = float("inf")
            for t in range(left.shape[0]):
                l_pts = left[t]
                r_pts = right[t]
                if len(l_pts) >= 2 and len(r_pts) >= 2:
                    for i in range(len(l_pts) - 1):
                        for j in range(len(r_pts) - 1):
                            d = segment_distance(l_pts[i], l_pts[i + 1], r_pts[j], r_pts[j + 1]) - 2.0 * self.link_radius_m
                            min_inter = min(min_inter, d)
                else:
                    dists = np.linalg.norm(l_pts[:, None, :] - r_pts[None, :, :], axis=-1) - 2.0 * self.link_radius_m
                    min_inter = min(min_inter, float(np.min(dists)))
            if min_inter < self.min_inter_arm_clearance_m:
                violations.append(
                    f"inter_arm_clearance ({min_inter:.4f}m < {self.min_inter_arm_clearance_m:.4f}m)"
                )

        return ClearanceReport(
            passed=len(violations) == 0,
            min_table_clearance_m=min_table,
            min_obstacle_clearance_m=min_obs,
            min_inter_arm_clearance_m=min_inter,
            violations=tuple(violations),
        )

    def screen_perturbed_layouts(
        self,
        layouts: Sequence[dict],
        planner: Callable[[dict], tuple[np.ndarray, np.ndarray | None]],
    ) -> list[ClearanceReport]:
        """Test a task or reset planner across nominal and perturbed object layouts."""
        reports = []
        for layout in layouts:
            left_pts, right_pts = planner(layout)
            reports.append(self.check_trajectory(left_pts, right_pts))
        return reports
