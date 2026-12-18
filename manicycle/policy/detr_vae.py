"""Clean DETR-VAE architecture for Action Chunking with Transformers (ACT)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from manicycle.policy.backbone import build_backbone
from manicycle.policy.transformer import (
    Transformer,
    TransformerEncoder,
    TransformerEncoderLayer,
)


def reparametrize(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = logvar.div(2).exp()
    eps = torch.randn_like(std)
    return mean + std * eps


def get_sinusoid_encoding_table(num_positions: int, hidden_dim: int) -> torch.Tensor:
    def _angle_vec(position: int) -> list[float]:
        return [position / np.power(10000, 2 * (idx // 2) / hidden_dim) for idx in range(hidden_dim)]

    table = np.array([_angle_vec(pos) for pos in range(num_positions)], dtype=np.float32)
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])
    return torch.from_numpy(table).unsqueeze(0)


class DETRVAE(nn.Module):
    """Conditional VAE + DETR Transformer predicting action chunks from RGB + proprioception."""

    def __init__(
        self,
        backbone: nn.Module,
        transformer: Transformer,
        encoder: TransformerEncoder,
        *,
        state_dim: int,
        action_dim: int,
        num_queries: int,
        num_cameras: int,
        hidden_dim: int,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.transformer = transformer
        self.encoder = encoder
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_queries = num_queries
        self.num_cameras = num_cameras
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
        self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)

        # CVAE encoder projections
        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.encoder_action_proj = nn.Linear(action_dim, hidden_dim)
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)
        self.latent_proj = nn.Linear(hidden_dim, latent_dim * 2)
        self.latent_out_proj = nn.Linear(latent_dim, hidden_dim)
        self.additional_pos_embed = nn.Embedding(2, hidden_dim)
        self.register_buffer("pos_table", get_sinusoid_encoding_table(2 + num_queries, hidden_dim))

    def encode_images(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract projected multi-camera spatial features and 2D positional encodings.

        Args:
            images: Tensor of shape `(B, num_cameras, 3, H, W)`.
        """
        batch_size, num_cam, channels, height, width = images.shape
        features_list, positions = self.backbone(images.reshape(batch_size * num_cam, channels, height, width))
        feat = features_list[-1]
        pos = positions[-1]
        _, feat_c, feat_h, feat_w = feat.shape
        feat = feat.view(batch_size, num_cam, feat_c, feat_h, feat_w)
        pos = pos.view(batch_size, num_cam, pos.shape[1], feat_h, feat_w)

        cam_srcs = [self.input_proj(feat[:, idx]) for idx in range(num_cam)]
        cam_pos = [pos[:, idx] for idx in range(num_cam)]
        src = torch.cat(cam_srcs, dim=3)
        pos_embed = torch.cat(cam_pos, dim=3)
        return src, pos_embed

    def forward(
        self,
        qpos: torch.Tensor,
        images: torch.Tensor,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
        *,
        return_decoder_features: bool = False,
    ):
        batch_size = qpos.shape[0]
        is_training = actions is not None

        if is_training:
            action_embed = self.encoder_action_proj(actions)
            qpos_embed = self.encoder_joint_proj(qpos).unsqueeze(1)
            cls_embed = self.cls_embed.weight.unsqueeze(0).repeat(batch_size, 1, 1)
            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], dim=1).permute(1, 0, 2)

            cls_joint_pad = torch.zeros((batch_size, 2), dtype=torch.bool, device=qpos.device)
            if is_pad is None:
                is_pad = torch.zeros((batch_size, actions.shape[1]), dtype=torch.bool, device=qpos.device)
            pad_mask = torch.cat([cls_joint_pad, is_pad], dim=1)
            pos_embed = self.pos_table.clone().detach().permute(1, 0, 2)

            encoder_out = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=pad_mask)
            latent_info = self.latent_proj(encoder_out[0])
            mu = latent_info[:, : self.latent_dim]
            logvar = latent_info[:, self.latent_dim :]
            latent_sample = reparametrize(mu, logvar)
        else:
            mu = None
            logvar = None
            latent_sample = torch.zeros((batch_size, self.latent_dim), dtype=qpos.dtype, device=qpos.device)

        latent_input = self.latent_out_proj(latent_sample)
        proprio_input = self.input_proj_robot_state(qpos)
        src, pos_embed = self.encode_images(images)

        hs = self.transformer(
            src,
            None,
            self.query_embed.weight,
            pos_embed,
            latent_input,
            proprio_input,
            self.additional_pos_embed.weight,
        )[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        if return_decoder_features:
            return a_hat, is_pad_hat, (mu, logvar), hs
        return a_hat, is_pad_hat, (mu, logvar)


def build_act_model(
    *,
    state_dim: int,
    action_dim: int,
    num_queries: int = 64,
    num_cameras: int = 2,
    hidden_dim: int = 256,
    dim_feedforward: int = 3200,
    vae_enc_layers: int = 4,
    tr_enc_layers: int = 4,
    tr_dec_layers: int = 7,
    nheads: int = 8,
    backbone_name: str = "dinov2_vits14",
    backbone_pretrained: bool = True,
    dropout: float = 0.1,
    pre_norm: bool = False,
) -> DETRVAE:
    backbone = build_backbone(backbone_name, hidden_dim=hidden_dim, pretrained=backbone_pretrained)
    transformer = Transformer(
        d_model=hidden_dim,
        dropout=dropout,
        nhead=nheads,
        dim_feedforward=dim_feedforward,
        num_encoder_layers=tr_enc_layers,
        num_decoder_layers=tr_dec_layers,
        normalize_before=pre_norm,
        return_intermediate_dec=True,
    )
    vae_layer = TransformerEncoderLayer(
        d_model=hidden_dim,
        nhead=nheads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation="relu",
        normalize_before=pre_norm,
    )
    vae_norm = nn.LayerNorm(hidden_dim) if pre_norm else None
    vae_encoder = TransformerEncoder(vae_layer, vae_enc_layers, vae_norm)
    return DETRVAE(
        backbone=backbone,
        transformer=transformer,
        encoder=vae_encoder,
        state_dim=state_dim,
        action_dim=action_dim,
        num_queries=num_queries,
        num_cameras=num_cameras,
        hidden_dim=hidden_dim,
    )
