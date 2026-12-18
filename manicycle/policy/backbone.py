"""Visual backbones (DINOv2 and ResNet) for ACT."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import torch
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter

from manicycle.policy.position_encoding import build_position_encoding


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with fixed statistics and affine parameters."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.register_buffer("weight", torch.ones(channels))
        self.register_buffer("bias", torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        num_batches_tracked_key = prefix + "num_batches_tracked"
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        weight = self.weight.reshape(1, -1, 1, 1)
        bias = self.bias.reshape(1, -1, 1, 1)
        running_var = self.running_var.reshape(1, -1, 1, 1)
        running_mean = self.running_mean.reshape(1, -1, 1, 1)
        scale = weight * (running_var + 1e-5).rsqrt()
        adjusted_bias = bias - running_mean * scale
        return tensor * scale + adjusted_bias


class ResNetBackbone(nn.Module):
    """Torchvision ResNet feature extractor."""

    def __init__(self, name: str = "resnet18", *, pretrained: bool = True) -> None:
        super().__init__()
        weight_map = {
            "resnet18": torchvision.models.ResNet18_Weights.DEFAULT,
            "resnet34": torchvision.models.ResNet34_Weights.DEFAULT,
            "resnet50": torchvision.models.ResNet50_Weights.DEFAULT,
        }
        if name not in weight_map:
            raise ValueError(f"Unsupported ResNet backbone: {name}")
        weights = weight_map[name] if pretrained else None
        backbone = getattr(torchvision.models, name)(weights=weights, norm_layer=FrozenBatchNorm2d)
        self.body = IntermediateLayerGetter(backbone, return_layers={"layer4": "0"})
        self.num_channels = 512 if name in {"resnet18", "resnet34"} else 2048

    def forward(self, tensor: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        return self.body(tensor)


class DINOv2Backbone(nn.Module):
    """Frozen DINOv2 ViT-S/14 visual feature extractor."""

    def __init__(self, model_name: str = "dinov2_vits14") -> None:
        super().__init__()
        if model_name != "dinov2_vits14":
            raise ValueError(f"Unsupported DINOv2 model: {model_name}")
        hub_dir = Path(torch.hub.get_dir())
        cached_repo = next(
            (
                path
                for path in (
                    hub_dir / "facebookresearch_dinov2_main",
                    hub_dir / "facebookresearch_dinov2_master",
                )
                if (path / "hubconf.py").is_file()
            ),
            None,
        )
        if cached_repo is not None:
            self.body = torch.hub.load(str(cached_repo), model_name, source="local")
        else:
            self.body = torch.hub.load("facebookresearch/dinov2", model_name)
        self.body.eval()
        for param in self.body.parameters():
            param.requires_grad = False
        self.num_channels = 384
        self.patch_size = 14

    def train(self, mode: bool = True) -> DINOv2Backbone:
        super().train(mode)
        self.body.eval()
        return self

    @torch.no_grad()
    def forward(self, tensor: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        _, _, height, width = tensor.shape
        out_h = height // self.patch_size
        out_w = width // self.patch_size
        layers = self.body.get_intermediate_layers(
            tensor,
            n=[11],
            reshape=False,
            return_class_token=False,
            norm=True,
        )
        tokens = layers[-1]
        feature_map = tokens.reshape(tokens.shape[0], out_h, out_w, self.num_channels).permute(0, 3, 1, 2)
        return OrderedDict([("0", feature_map)])


class Joiner(nn.Sequential):
    """Pairs a spatial visual backbone with 2D sinusoidal position embeddings."""

    def __init__(self, backbone: nn.Module, position_embedding: nn.Module) -> None:
        super().__init__(backbone, position_embedding)
        self.num_channels = backbone.num_channels

    def forward(self, tensor: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        features = self[0](tensor)
        out: list[torch.Tensor] = []
        pos: list[torch.Tensor] = []
        for _, feat in features.items():
            out.append(feat)
            pos.append(self[1](feat).to(feat.dtype))
        return out, pos


def build_backbone(
    name: str = "dinov2_vits14",
    *,
    hidden_dim: int = 256,
    pretrained: bool = True,
) -> Joiner:
    position_embedding = build_position_encoding(hidden_dim)
    if name.startswith("dinov2"):
        backbone: nn.Module = DINOv2Backbone(name)
    else:
        backbone = ResNetBackbone(name, pretrained=pretrained)
    return Joiner(backbone, position_embedding)
