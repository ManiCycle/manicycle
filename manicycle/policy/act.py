"""ACT policy module with offset-weighted masked chunk reconstruction loss."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from manicycle.policy.detr_vae import build_act_model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ACTConfig:
    """Configuration for the ManiCycle ACT visuomotor policy."""

    chunk_size: int = 64
    backbone: str = "dinov2_vits14"
    backbone_pretrained: bool = True
    image_height: int = 224
    image_width: int = 224
    hidden_dim: int = 256
    dim_feedforward: int = 3200
    vae_enc_layers: int = 4
    tr_enc_layers: int = 4
    tr_dec_layers: int = 7
    nheads: int = 8
    kl_weight: float = 10.0
    dropout: float = 0.1
    pre_norm: bool = False
    offset_weights: tuple[float, ...] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ActShape:
    """Observation and action dimensions for a robot task.

    Reference task dimensions:
      - LIBERO: state_dim=8, action_dim=8, num_cameras=2
      - xArm cup handover: state_dim=16, action_dim=16, num_cameras=3
      - xArm bowl placement: state_dim=8, action_dim=8, num_cameras=2
      - SO-101 coin insertion: state_dim=6, action_dim=6, num_cameras=1
    """

    state_dim: int
    action_dim: int
    num_cameras: int


def kl_divergence(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Batch-mean KL divergence against N(0, I)."""
    if mean.ndim == 4:
        mean = mean.view(mean.size(0), mean.size(1))
    if logvar.ndim == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))
    klds = -0.5 * (1.0 + logvar - mean.pow(2) - logvar.exp())
    return klds.sum(dim=1).mean()


def weighted_masked_action_l1(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    is_pad: torch.Tensor,
    offset_weights: torch.Tensor | Sequence[float] | None = None,
) -> torch.Tensor:
    """Compute the masked, offset-weighted L1 action reconstruction loss.

    L_act = sum_{i,k} m_{ik} w_k ||a_hat_{ik} - a_{ik}||_1 / (d * sum_{i,k} m_{ik} w_k)

    Args:
        predictions: Normalized predicted action chunks `(B, K, d)`.
        targets: Normalized demonstrated action chunks `(B, K, d)`.
        is_pad: Boolean padding mask `(B, K)` where True denotes invalid/padded offsets.
        offset_weights: Optional non-negative weights `w_k` of shape `(K,)`.
    """
    _, horizon, action_dim = predictions.shape
    valid_mask = (~is_pad).to(dtype=predictions.dtype)  # (B, K)
    if offset_weights is None:
        weights = torch.ones((1, horizon), dtype=predictions.dtype, device=predictions.device)
    else:
        weights = torch.as_tensor(offset_weights, dtype=predictions.dtype, device=predictions.device).reshape(1, horizon)
        if torch.any(weights < 0):
            raise ValueError("offset_weights must be non-negative")
    effective_weight = valid_mask * weights  # (B, K)
    denom = action_dim * effective_weight.sum()
    if denom.item() <= 0.0:
        return predictions.sum() * 0.0
    l1_per_step = F.l1_loss(predictions, targets, reduction="none").sum(dim=-1)  # (B, K)
    return (effective_weight * l1_per_step).sum() / denom


def normalize_rgb_images(images: np.ndarray | torch.Tensor, device: str | torch.device = "cpu") -> torch.Tensor:
    """Convert uint8/float RGB images `(B, C_cam, H, W, 3)` to ImageNet-normalized `(B, C_cam, 3, H, W)`."""
    tensor = torch.as_tensor(images, device=device, dtype=torch.float32)
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[-1] == 3:
        tensor = tensor.permute(0, 1, 4, 2, 3)
    if tensor.max() > 1.5:
        tensor = tensor / 255.0
    mean = tensor.new_tensor(IMAGENET_MEAN).reshape(1, 1, 3, 1, 1)
    std = tensor.new_tensor(IMAGENET_STD).reshape(1, 1, 3, 1, 1)
    return (tensor - mean) / std


class ACTPolicy(nn.Module):
    """Action Chunking Transformer policy for visuomotor manipulation."""

    def __init__(self, config: ACTConfig, shape: ActShape) -> None:
        super().__init__()
        self.config = config
        self.shape = shape
        self.kl_weight = float(config.kl_weight)
        self.model = build_act_model(
            state_dim=shape.state_dim,
            action_dim=shape.action_dim,
            num_queries=config.chunk_size,
            num_cameras=shape.num_cameras,
            hidden_dim=config.hidden_dim,
            dim_feedforward=config.dim_feedforward,
            vae_enc_layers=config.vae_enc_layers,
            tr_enc_layers=config.tr_enc_layers,
            tr_dec_layers=config.tr_dec_layers,
            nheads=config.nheads,
            backbone_name=config.backbone,
            backbone_pretrained=config.backbone_pretrained,
            dropout=config.dropout,
            pre_norm=config.pre_norm,
        )
        if config.offset_weights is not None:
            if len(config.offset_weights) != config.chunk_size:
                raise ValueError(
                    f"offset_weights length ({len(config.offset_weights)}) must match chunk_size ({config.chunk_size})"
                )
            self.register_buffer("offset_weights", torch.tensor(config.offset_weights, dtype=torch.float32))
        else:
            self.offset_weights = None

    @property
    def action_head(self) -> nn.Linear:
        """Linear readout layer targeted by weight-space programming."""
        return self.model.action_head

    def extract_decoder_features(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Run prior-only inference and return decoder hidden features `h` before `action_head`."""
        _, _, _, features = self.model(state, images, return_decoder_features=True)
        return features

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor] | torch.Tensor:
        if actions is None or is_pad is None:
            predictions, _, _ = self.model(state, images)
            return predictions

        actions = actions[:, : self.model.num_queries]
        is_pad = is_pad[:, : self.model.num_queries]
        predictions, _, (mean, logvar) = self.model(state, images, actions=actions, is_pad=is_pad)
        l1 = weighted_masked_action_l1(predictions, actions, is_pad, self.offset_weights)
        kl = kl_divergence(mean, logvar)
        loss = l1 + self.kl_weight * kl
        return {"loss": loss, "l1": l1, "kl": kl}


@contextmanager
def cached_backbone_features(policy: ACTPolicy, features: torch.Tensor):
    """Temporarily feed precomputed frozen backbone features `(B, num_cam, C, H, W)` into ACT."""
    backbone = policy.model.backbone
    original_forward = backbone.forward

    def _cached_forward(_: torch.Tensor):
        flat = features.flatten(0, 1)
        return [flat], [backbone[1](flat).to(flat.dtype)]

    backbone.forward = _cached_forward
    try:
        yield
    finally:
        backbone.forward = original_forward
