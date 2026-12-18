"""Reference single-arm bowl placement workflow: digital twin screening and WSP head editing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from manicycle.twin.screening import BoxObstacle, ClearanceReport, WorkstationTwin
from manicycle.wsp.editor import HeadEditResult, apply_edit_to_checkpoint, fit_action_head_edit


def screen_bowl_trajectory(
    arm_waypoints: np.ndarray,
    *,
    table_z_m: float = 0.0,
    obstacles: list[BoxObstacle] | None = None,
) -> ClearanceReport:
    """Screen a single-arm bowl solve or reset trajectory for tabletop and obstacle clearance."""
    twin = WorkstationTwin(
        table_z_m=table_z_m,
        min_table_clearance_m=0.015,
        min_obstacle_clearance_m=0.025,
        obstacles=obstacles or [],
    )
    return twin.check_trajectory(arm_waypoints)


def edit_bowl_action_head(
    fit_features: np.ndarray,
    fit_base_actions: np.ndarray,
    fit_teacher_actions: np.ndarray,
    guard_features: np.ndarray,
    *,
    val_features: np.ndarray | None = None,
    val_base_actions: np.ndarray | None = None,
    val_teacher_actions: np.ndarray | None = None,
    guard_weight: float = 12.0,
    ridge: float = 0.02,
) -> HeadEditResult:
    """Repair bowl release/alignment errors using guarded multi-row WSP."""
    max_step = np.array([0.06] * 7 + [0.02], dtype=np.float64)
    return fit_action_head_edit(
        fit_features=fit_features,
        fit_base_actions=fit_base_actions,
        fit_target_actions=fit_teacher_actions,
        guard_features=guard_features,
        val_features=val_features,
        val_base_actions=val_base_actions,
        val_target_actions=val_teacher_actions,
        guard_weight=guard_weight,
        ridge=ridge,
        max_step_change=max_step,
        max_guard_ratio=0.25,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--evidence",
        type=Path,
        required=True,
        help="NPZ with fit_h, fit_base, fit_teacher, guard_h (and optional val_h, val_base, val_teacher)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.evidence, allow_pickle=False)
    edit = edit_bowl_action_head(
        fit_features=data["fit_h"],
        fit_base_actions=data["fit_base"],
        fit_teacher_actions=data["fit_teacher"],
        guard_features=data["guard_h"],
        val_features=data["val_h"] if "val_h" in data else None,
        val_base_actions=data["val_base"] if "val_base" in data else None,
        val_teacher_actions=data["val_teacher"] if "val_teacher" in data else None,
    )
    report = {"passed": edit.passed, "reason": edit.reason, "summary": edit.target_effect_summary}
    if edit.passed:
        saved = apply_edit_to_checkpoint(args.checkpoint, args.output, edit)
        report["saved_checkpoint"] = str(saved)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
