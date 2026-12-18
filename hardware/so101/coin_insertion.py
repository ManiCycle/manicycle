"""SO-101 coin pickup and insertion: 10 Hz ACT deployment and WSP head editing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from hardware.so101.guard import HardwareGuard, HardwareLimits
from manicycle.data.dataset import NormalizationStats
from manicycle.policy.act import ACTConfig, ACTPolicy, ActShape, normalize_rgb_images
from manicycle.policy.chunks import TemporalEnsembleBuffer
from manicycle.wsp.editor import HeadEditResult, apply_edit_to_checkpoint, fit_action_head_edit


class CoinInsertionPolicyRunner:
    """Runs 6D ACT at 10 Hz with 40-step temporal ensembling."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        ensemble_window: int = 40,
        limits: HardwareLimits | None = None,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.config = ACTConfig(**ckpt["model_config"])
        self.shape = ActShape(**ckpt.get("shape", {"state_dim": 6, "action_dim": 6, "num_cameras": 1}))
        self.stats = NormalizationStats.from_dict(ckpt["stats"])

        self.policy = ACTPolicy(self.config, self.shape)
        self.policy.load_state_dict(ckpt["model"])
        self.policy.to(self.device).eval()

        self.buffer = TemporalEnsembleBuffer(window=ensemble_window, decay=0.0)
        self.guard = HardwareGuard(limits)

    def reset(self) -> None:
        self.buffer.reset()

    @torch.inference_mode()
    def step(self, rgb_frame: np.ndarray, qpos_6d: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Predict an action chunk, apply temporal ensembling, and check physical soft limits."""
        state = np.asarray(qpos_6d, dtype=np.float32).reshape(6)
        img_t = normalize_rgb_images(rgb_frame[None, None], device=self.device)
        state_norm = (state - self.stats.state_mean) / self.stats.state_std
        state_t = torch.as_tensor(state_norm[None], device=self.device, dtype=torch.float32)

        features = self.policy.extract_decoder_features(img_t, state_t)
        norm_chunk = self.policy.action_head(features)[0].float().cpu().numpy()
        phys_chunk = norm_chunk * self.stats.action_std + self.stats.action_mean

        action, _ = self.buffer.push_and_sample(phys_chunk)
        self.guard.check_action(action)
        return action, features[0].float().cpu().numpy()


def edit_coin_insertion_head(
    fit_features: np.ndarray,
    fit_base_actions: np.ndarray,
    fit_target_actions: np.ndarray,
    guard_features: np.ndarray,
    *,
    rows: Sequence[int] = (1, 5),
    ridge: float = 0.35,
    guard_weight: float = 10.0,
) -> HeadEditResult:
    """Fit a guarded action-head edit for coin pickup/insertion (e.g., shoulder_lift and gripper)."""
    return fit_action_head_edit(
        fit_features=fit_features,
        fit_base_actions=fit_base_actions[:, list(rows)],
        fit_target_actions=fit_target_actions[:, list(rows)],
        guard_features=guard_features,
        rows=rows,
        guard_weight=guard_weight,
        ridge=ridge,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True, help="NPZ with fit_h, fit_base, fit_target, guard_h")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 5], help="Action-head rows to edit")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.evidence, allow_pickle=False)
    edit = edit_coin_insertion_head(
        fit_features=data["fit_h"],
        fit_base_actions=data["fit_base"],
        fit_target_actions=data["fit_target"],
        guard_features=data["guard_h"],
        rows=args.rows,
    )
    report = {"passed": edit.passed, "reason": edit.reason, "summary": edit.target_effect_summary}
    if edit.passed:
        saved = apply_edit_to_checkpoint(args.checkpoint, args.output, edit)
        report["saved_checkpoint"] = str(saved)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
