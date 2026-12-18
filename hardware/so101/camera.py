"""Pinhole camera intrinsics and base-to-camera extrinsics calibration via OpenCV chessboard."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _board_points(columns: int, rows: int, square_m: float) -> np.ndarray:
    if columns < 3 or rows < 3 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError("Use at least 3x3 inner corners and a positive square pitch in metres")
    pts = np.zeros((columns * rows, 3), dtype=np.float32)
    pts[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square_m
    return pts


def _detect_corners(image_path: Path, columns: int, rows: int) -> tuple[tuple[int, int], np.ndarray | None]:
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot read image: {image_path}")
    found, corners = cv2.findChessboardCornersSB(gray, (columns, rows))
    return (gray.shape[1], gray.shape[0]), (corners if found else None)


def calibrate_intrinsics(images: list[Path], columns: int, rows: int, square_m: float) -> dict:
    """Estimate pinhole intrinsics and distortion coefficients from chessboard views."""
    obj_pts = _board_points(columns, rows, square_m)
    img_pts = []
    accepted = []
    size = None
    for path in images:
        img_size, corners = _detect_corners(path, columns, rows)
        if size is not None and size != img_size:
            raise ValueError("All calibration images must share the same resolution")
        size = img_size
        if corners is not None:
            img_pts.append(corners)
            accepted.append(str(path))
    if len(accepted) < 6:
        raise ValueError(f"Need at least 6 detected views, got {len(accepted)}")
    rms, matrix, dist, _, _ = cv2.calibrateCamera([obj_pts] * len(accepted), img_pts, size, None, None)
    return {
        "image_size": list(size),
        "board": {"columns": columns, "rows": rows, "square_m": square_m},
        "camera_matrix": matrix.tolist(),
        "distortion_coefficients": dist.ravel().tolist(),
        "rms_px": float(rms),
        "accepted_images": accepted,
    }


def calibrate_extrinsics(
    image: Path,
    calibration: dict,
    T_base_from_board: np.ndarray,
    *,
    reverse_corners: bool = False,
) -> dict:
    """Estimate `T_camera_from_base` and `T_base_from_camera` from a known board pose."""
    board = calibration["board"]
    obj_pts = _board_points(**board)
    transform = np.asarray(T_base_from_board, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("T_base_from_board must be a finite 4x4 matrix")

    size, corners = _detect_corners(image, board["columns"], board["rows"])
    if list(size) != calibration["image_size"]:
        raise ValueError("Extrinsics image resolution does not match intrinsics")
    if corners is None:
        raise ValueError(f"Chessboard not detected in {image}")
    if reverse_corners:
        corners = np.ascontiguousarray(corners[::-1])

    matrix = np.asarray(calibration["camera_matrix"], dtype=np.float64)
    dist = np.asarray(calibration["distortion_coefficients"], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, corners, matrix, dist)
    if not ok:
        raise RuntimeError("solvePnP failed")

    T_cam_board = np.eye(4, dtype=np.float64)
    T_cam_board[:3, :3], _ = cv2.Rodrigues(rvec)
    T_cam_board[:3, 3] = tvec.ravel()
    T_cam_base = T_cam_board @ np.linalg.inv(transform)
    return {
        **calibration,
        "T_camera_from_base": T_cam_base.tolist(),
        "T_base_from_camera": np.linalg.inv(T_cam_base).tolist(),
    }


def save_calibration(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
