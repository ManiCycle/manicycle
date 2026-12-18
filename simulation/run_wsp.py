"""Apply Weight-Space Programming (WSP) to an ACT checkpoint from recorded rollout traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from manicycle.wsp.editor import (
    apply_edit_to_checkpoint,
    fit_single_row_edit,
    verify_linear_replay,
)


def extract_blended_features(trace_dir: Path, row: int, *, step_start: int = 0, step_end: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct temporally blended decoder features `h` and predicted scalar actions for `row`."""
    hidden = np.load(trace_dir / "head_features.npy")  # (num_requests, chunk_size, hidden_dim)
    actions = json.loads((trace_dir / "actions.json").read_text())
    selected = [r for r in actions if r["step"] >= step_start and (step_end is None or r["step"] <= step_end)]
    if not selected:
        raise ValueError(f"No steps selected in {trace_dir} within [{step_start}, {step_end}]")

    feats = []
    vals = []
    for entry in selected:
        timing = entry["timing"]
        blended_h = sum(
            w * hidden[req_id, q_idx]
            for req_id, q_idx, w in zip(timing["request_ids"], timing["query_indices"], timing["weights"])
        )
        feats.append(blended_h)
        vals.append(entry["predicted_action"][row])
    return np.asarray(feats, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-traces", type=Path, nargs="+", required=True, help="Failed rollout trace dirs for fitting")
    parser.add_argument("--guard-traces", type=Path, nargs="+", required=True, help="Successful rollout trace dirs to preserve")
    parser.add_argument("--held-traces", type=Path, nargs="*", default=[], help="Optional held-out failure traces")
    parser.add_argument("--row", type=int, default=7, help="Action-head row index (e.g., 7 for Panda gripper)")
    parser.add_argument("--target-value", type=float, default=0.075, help="Desired physical target for the edited row")
    parser.add_argument("--step-window", type=int, nargs=2, default=[0, 600], help="Step range [start, end] for failure window")
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--max-guard-change", type=float, default=0.002)
    args = parser.parse_args()

    fit_h, fit_a = zip(*(extract_blended_features(p, args.row, step_start=args.step_window[0], step_end=args.step_window[1]) for p in args.fit_traces))
    guard_h, guard_a = zip(*(extract_blended_features(p, args.row) for p in args.guard_traces))
    fit_h_arr, fit_a_arr = np.concatenate(fit_h), np.concatenate(fit_a)
    guard_h_arr, guard_a_arr = np.concatenate(guard_h), np.concatenate(guard_a)

    held_h_arr = held_a_arr = None
    if args.held_traces:
        hh, ha = zip(*(extract_blended_features(p, args.row, step_start=args.step_window[0], step_end=args.step_window[1]) for p in args.held_traces))
        held_h_arr, held_a_arr = np.concatenate(hh), np.concatenate(ha)

    edit = fit_single_row_edit(
        row=args.row,
        fit_features=fit_h_arr,
        fit_actions=fit_a_arr,
        guard_features=guard_h_arr,
        guard_actions=guard_a_arr,
        target_value=args.target_value,
        held_features=held_h_arr,
        held_actions=held_a_arr,
        ridge=args.ridge,
        max_guard_change=args.max_guard_change,
    )
    report = {"passed": edit.passed, "reason": edit.reason, "summary": edit.target_effect_summary}

    if edit.passed:
        parent_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        w_key = next(k for k in parent_ckpt["model"] if k.endswith("action_head.weight"))
        b_key = w_key.removesuffix("weight") + "bias"
        w_before = parent_ckpt["model"][w_key].float().numpy().copy()
        b_before = parent_ckpt["model"][b_key].float().numpy().copy()
        action_std = np.asarray(parent_ckpt["stats"]["action_std"], dtype=np.float64)

        saved_path = apply_edit_to_checkpoint(args.checkpoint, args.output, edit)
        reloaded = torch.load(saved_path, map_location="cpu", weights_only=False)
        replay = verify_linear_replay(
            w_before,
            b_before,
            reloaded["model"][w_key].float().numpy(),
            reloaded["model"][b_key].float().numpy(),
            action_std,
            edit,
            fit_h_arr,
            guard_h_arr,
        )
        report["replay_check"] = {
            "passed": replay.passed,
            "max_prediction_error": replay.max_prediction_error,
            "max_guard_change": replay.max_guard_change,
            "mean_target_change": replay.mean_target_change,
        }
        report["saved_checkpoint"] = str(saved_path)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
