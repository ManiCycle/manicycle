"""Reference bimanual cup handover workflow: digital twin screening and WSP release editing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hardware.xarm.gripper import HANDOVER_G2
from manicycle.twin.screening import BoxObstacle, ClearanceReport, WorkstationTwin
from manicycle.wsp.editor import HeadEditResult, apply_edit_to_checkpoint, fit_single_row_edit


def screen_handover_trajectories(
    left_waypoints: np.ndarray,
    right_waypoints: np.ndarray,
    *,
    table_z_m: float = 0.0,
    obstacles: list[BoxObstacle] | None = None,
) -> ClearanceReport:
    """Check bimanual cup handover trajectories for tabletop, camera, and inter-arm clearance."""
    twin = WorkstationTwin(
        table_z_m=table_z_m,
        min_table_clearance_m=0.015,
        min_obstacle_clearance_m=0.025,
        min_inter_arm_clearance_m=0.050,
        obstacles=obstacles or [],
    )
    return twin.check_trajectory(left_waypoints, right_waypoints)


def edit_handover_gripper_head(
    fit_features: np.ndarray,
    fit_widths_m: np.ndarray,
    guard_features: np.ndarray,
    guard_widths_m: np.ndarray,
    *,
    giver_side: str = "left",
    held_features: np.ndarray | None = None,
    held_widths_m: np.ndarray | None = None,
    target_release_width_m: float = 0.038,
    max_guard_change_m: float = 0.002,
    ridge: float = 0.01,
) -> HeadEditResult:
    """Repair a missed giving-gripper release at transfer via single-row WSP."""
    if giver_side not in {"left", "right"}:
        raise ValueError("giver_side must be 'left' or 'right'")
    jaw_row = 7 if giver_side == "left" else 15
    return fit_single_row_edit(
        row=jaw_row,
        fit_features=fit_features,
        fit_actions=fit_widths_m,
        guard_features=guard_features,
        guard_actions=guard_widths_m,
        target_value=target_release_width_m,
        held_features=held_features,
        held_actions=held_widths_m,
        ridge=ridge,
        max_guard_change=max_guard_change_m,
        action_bounds=(0.0, 0.050),
        crossing_thresholds=(HANDOVER_G2.close_threshold_m, HANDOVER_G2.open_threshold_m),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True, help="NPZ with fit_h, fit_w, guard_h, guard_w")
    parser.add_argument("--giver", choices=("left", "right"), default="left")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.evidence, allow_pickle=False)
    edit = edit_handover_gripper_head(
        fit_features=data["fit_h"],
        fit_widths_m=data["fit_w"],
        guard_features=data["guard_h"],
        guard_widths_m=data["guard_w"],
        giver_side=args.giver,
        held_features=data["held_h"] if "held_h" in data else None,
        held_widths_m=data["held_w"] if "held_w" in data else None,
    )
    report = {"passed": edit.passed, "reason": edit.reason, "summary": edit.target_effect_summary}
    if edit.passed:
        saved = apply_edit_to_checkpoint(args.checkpoint, args.output, edit)
        report["saved_checkpoint"] = str(saved)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
