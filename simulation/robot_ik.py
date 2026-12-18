"""Bounded resolved-rate inverse kinematics for the 7-DoF Panda arm in LIBERO."""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

# Standard Franka Panda joint limits (radians)
PANDA_JOINT_LIMITS = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ],
    dtype=np.float64,
)


def bounded_ik(
    jacobian: np.ndarray,
    twist_error: np.ndarray,
    qpos: np.ndarray,
    home_qpos: np.ndarray,
    *,
    max_step_rad: float = 0.035,
    margin_rad: float = 0.02,
    posture_weight: float = 0.02,
) -> np.ndarray:
    """Solve a bounded least-squares joint increment respecting joint limits and step bounds."""
    jac = np.asarray(jacobian, dtype=np.float64)
    q = np.asarray(qpos, dtype=np.float64)
    err = np.asarray(twist_error, dtype=np.float64)
    home = np.asarray(home_qpos, dtype=np.float64)

    lower = np.maximum(-max_step_rad, PANDA_JOINT_LIMITS[:, 0] + margin_rad - q)
    upper = np.minimum(max_step_rad, PANDA_JOINT_LIMITS[:, 1] - margin_rad - q)
    lower = np.clip(lower, -max_step_rad, max_step_rad - 1e-8)
    upper = np.clip(upper, -max_step_rad + 1e-8, max_step_rad)

    posture_pull = np.clip(0.1 * (home - q), -0.02, 0.02)
    a_mat = np.vstack([jac, posture_weight * np.eye(7)])
    b_vec = np.r_[err, posture_weight * posture_pull]
    result = lsq_linear(a_mat, b_vec, bounds=(lower, upper), method="bvls", tol=1e-8, max_iter=50)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError("Constrained Panda IK failed to converge")
    return result.x
