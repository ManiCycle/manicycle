"""Unified ACT inference wrapper for xArm deployment (handover 16D or bowl placement 8D)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from manicycle.data.dataset import NormalizationStats
from manicycle.policy.act import ACTConfig, ACTPolicy, ActShape, normalize_rgb_images
from manicycle.policy.chunks import ACTChunkCursor


class XArmACTDeployer:
    """Loads an ACT checkpoint, runs inference, and serves temporally blended joint/gripper targets."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        control_hz: float = 30.0,
        execute_steps: int = 32,
        temporal_agg_decay: float = 0.01,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.config = ACTConfig(**ckpt["model_config"])
        shape_dict = ckpt["shape"]
        self.shape = ActShape(**shape_dict)
        self.stats = NormalizationStats.from_dict(ckpt["stats"])

        self.policy = ACTPolicy(self.config, self.shape)
        self.policy.load_state_dict(ckpt["model"])
        self.policy.to(self.device).eval()

        joint_cols = list(range(7)) if self.shape.action_dim == 8 else [*range(7), *range(8, 15)]
        self.cursor = ACTChunkCursor(
            n_action_steps=execute_steps,
            query_dt_s=1.0 / control_hz,
            temporal_agg_decay=temporal_agg_decay,
            interpolate_indices=joint_cols,
        )
        self._request_id = 0

    def reset(self) -> None:
        self.cursor.reset()
        self._request_id = 0

    @torch.inference_mode()
    def infer_chunk(
        self,
        rgb_views: np.ndarray,
        state: Sequence[float],
        timestamp_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one forward pass and enqueue the predicted chunk; returns `(chunk_phys, decoder_features)`."""
        state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
        if state_arr.shape != (self.shape.state_dim,):
            raise ValueError(f"Expected state_dim={self.shape.state_dim}, got {state_arr.shape}")
        img_t = normalize_rgb_images(rgb_views[None], device=self.device)
        state_norm = (state_arr - self.stats.state_mean) / self.stats.state_std
        state_t = torch.as_tensor(state_norm[None], device=self.device, dtype=torch.float32)

        use_amp = self.device.startswith("cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            features = self.policy.extract_decoder_features(img_t, state_t)
            norm_chunk = self.policy.action_head(features)[0].float().cpu().numpy()
        phys_chunk = norm_chunk * self.stats.action_std + self.stats.action_mean
        self.cursor.add(self._request_id, timestamp_s, phys_chunk)
        self._request_id += 1
        return phys_chunk, features[0].float().cpu().numpy()

    def sample_action(self, now_s: float) -> tuple[np.ndarray, dict]:
        """Return the temporally blended physical joint/gripper command at `now_s`."""
        return self.cursor.sample(now_s)
