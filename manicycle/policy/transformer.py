from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn


class Transformer(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
        return_intermediate_dec: bool = False,
        separate_image_conditioning: bool = False,
        image_gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.separate_image_conditioning = separate_image_conditioning
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            normalize_before=normalize_before,
        )
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_norm = nn.LayerNorm(d_model)
        if separate_image_conditioning:
            if normalize_before:
                raise ValueError("Hand-aware gated image conditioning currently requires pre_norm=false.")
            decoder_layer = GatedImageTransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                image_gate_init=image_gate_init,
            )
            self.decoder: nn.Module = GatedImageTransformerDecoder(
                decoder_layer,
                num_decoder_layers,
                decoder_norm,
                return_intermediate=return_intermediate_dec,
            )
        else:
            decoder_layer = TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                normalize_before=normalize_before,
            )
            self.decoder = TransformerDecoder(
                decoder_layer,
                num_decoder_layers,
                decoder_norm,
                return_intermediate=return_intermediate_dec,
            )
        self._reset_parameters()
        if separate_image_conditioning:
            assert isinstance(self.decoder, GatedImageTransformerDecoder)
            self.decoder.reset_image_gates(image_gate_init)

    def _reset_parameters(self) -> None:
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        src: Tensor,
        mask: Optional[Tensor],
        query_embed: Tensor,
        pos_embed: Tensor,
        latent_input: Optional[Tensor] = None,
        proprio_input: Optional[Tensor] = None,
        additional_pos_embed: Optional[Tensor] = None,
    ) -> Tensor:
        if self.separate_image_conditioning:
            raise RuntimeError("Use forward_separate_sources() with hand-aware gated image conditioning.")
        if len(src.shape) == 4:
            batch_size, _, _, _ = src.shape
            src = src.flatten(2).permute(2, 0, 1)
            pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
            query_embed = query_embed.unsqueeze(1).repeat(1, batch_size, 1)

            if latent_input is not None and proprio_input is not None and additional_pos_embed is not None:
                additional_pos_embed = additional_pos_embed.unsqueeze(1).repeat(1, batch_size, 1)
                pos_embed = torch.cat([additional_pos_embed, pos_embed], dim=0)
                addition_input = torch.stack([latent_input, proprio_input], dim=0)
                src = torch.cat([addition_input, src], dim=0)
        else:
            if len(src.shape) != 3:
                raise ValueError(f"Expected source to have rank 3 or 4, got shape {tuple(src.shape)}.")
            batch_size, _, _ = src.shape
            src = src.permute(1, 0, 2)
            pos_embed = pos_embed.unsqueeze(1).repeat(1, batch_size, 1)
            query_embed = query_embed.unsqueeze(1).repeat(1, batch_size, 1)

        target = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
        hidden_states = self.decoder(
            target,
            memory,
            memory_key_padding_mask=mask,
            pos=pos_embed,
            query_pos=query_embed,
        )
        return hidden_states.transpose(1, 2)

    def forward_separate_sources(
        self,
        base_src: Tensor,
        base_pos_embed: Tensor,
        image_src: Tensor,
        image_pos_embed: Tensor,
        query_embed: Tensor,
    ) -> Tensor:
        """Decode from a hand/proprio trunk and an independently gated RGB memory."""
        if not self.separate_image_conditioning:
            raise RuntimeError("Separate-source decoding is not enabled for this Transformer.")
        if base_src.ndim != 3 or image_src.ndim != 3:
            raise ValueError("Separate sources must use batch-first rank-3 tensors.")
        batch_size = base_src.shape[0]
        base_sequence = base_src.permute(1, 0, 2)
        image_sequence = image_src.permute(1, 0, 2)
        base_pos = base_pos_embed.unsqueeze(1).repeat(1, batch_size, 1)
        image_pos = image_pos_embed.unsqueeze(1).repeat(1, batch_size, 1)
        base_memory = self.encoder(base_sequence, pos=base_pos)
        image_memory = self.encoder(image_sequence, pos=image_pos)
        query_pos = query_embed.unsqueeze(1).repeat(1, batch_size, 1)
        target = torch.zeros_like(query_pos)
        assert isinstance(self.decoder, GatedImageTransformerDecoder)
        hidden_states = self.decoder(
            target,
            base_memory,
            image_memory,
            base_pos=base_pos,
            image_pos=image_pos,
            query_pos=query_pos,
        )
        return hidden_states.transpose(1, 2)


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: nn.Module, num_layers: int, norm: nn.Module | None = None) -> None:
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src: Tensor,
        mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ) -> Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
        if self.norm is not None:
            output = self.norm(output)
        return output


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        decoder_layer: nn.Module,
        num_layers: int,
        norm: nn.Module | None = None,
        *,
        return_intermediate: bool = False,
    ) -> None:
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(
        self,
        target: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ) -> Tensor:
        output = target
        intermediate: list[Tensor] = []
        for layer in self.layers:
            output = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
            )
            if self.return_intermediate:
                assert self.norm is not None
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)
        return output.unsqueeze(0)


class GatedImageTransformerDecoder(nn.Module):
    """ACT decoder whose RGB update is an optional residual, not shared memory."""

    def __init__(
        self,
        decoder_layer: nn.Module,
        num_layers: int,
        norm: nn.Module | None = None,
        *,
        return_intermediate: bool = False,
    ) -> None:
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.norm = norm
        self.return_intermediate = return_intermediate

    def reset_image_gates(self, bias: float) -> None:
        for layer in self.layers:
            assert isinstance(layer, GatedImageTransformerDecoderLayer)
            nn.init.zeros_(layer.image_gate.weight)
            nn.init.constant_(layer.image_gate.bias, bias)

    def forward(
        self,
        target: Tensor,
        base_memory: Tensor,
        image_memory: Tensor,
        *,
        base_pos: Tensor,
        image_pos: Tensor,
        query_pos: Tensor,
    ) -> Tensor:
        output = target
        intermediate: list[Tensor] = []
        for layer in self.layers:
            output = layer(
                output,
                base_memory,
                image_memory,
                base_pos=base_pos,
                image_pos=image_pos,
                query_pos=query_pos,
            )
            if self.return_intermediate:
                assert self.norm is not None
                intermediate.append(self.norm(output))
        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate[-1] = output
        if self.return_intermediate:
            return torch.stack(intermediate)
        return output.unsqueeze(0)


class GatedImageTransformerDecoderLayer(nn.Module):
    """Read the selected-hand trunk first, then add a low-initialized RGB residual."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        activation: str,
        image_gate_init: float,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.base_cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.image_cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.image_gate = nn.Linear(d_model * 2, 1)
        nn.init.zeros_(self.image_gate.weight)
        nn.init.constant_(self.image_gate.bias, image_gate_init)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.activation = _get_activation_fn(activation)
        self.last_image_gate: Tensor | None = None
        self.last_image_residual_ratio: Tensor | None = None

    @staticmethod
    def with_pos_embed(tensor: Tensor, pos: Tensor | None) -> Tensor:
        return tensor if pos is None else tensor + pos

    def forward(
        self,
        target: Tensor,
        base_memory: Tensor,
        image_memory: Tensor,
        *,
        base_pos: Tensor,
        image_pos: Tensor,
        query_pos: Tensor,
    ) -> Tensor:
        query = key = self.with_pos_embed(target, query_pos)
        update = self.self_attn(query, key, value=target, need_weights=False)[0]
        target = self.norm1(target + self.dropout1(update))

        update = self.base_cross_attn(
            query=self.with_pos_embed(target, query_pos),
            key=self.with_pos_embed(base_memory, base_pos),
            value=base_memory,
            need_weights=False,
        )[0]
        target = self.norm2(target + self.dropout2(update))

        image_update = self.image_cross_attn(
            query=self.with_pos_embed(target, query_pos),
            key=self.with_pos_embed(image_memory, image_pos),
            value=image_memory,
            need_weights=False,
        )[0]
        image_gate = torch.sigmoid(self.image_gate(torch.cat([target, image_update], dim=-1)))
        gated_image_update = image_gate * image_update
        self.last_image_gate = image_gate.detach()
        self.last_image_residual_ratio = (
            gated_image_update.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-6)
        ).detach()
        target = self.norm3(target + self.dropout3(gated_image_update))

        update = self.linear2(self.dropout(self.activation(self.linear1(target))))
        return self.norm4(target + self.dropout4(update))


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    @staticmethod
    def with_pos_embed(tensor: Tensor, pos: Optional[Tensor]) -> Tensor:
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ) -> Tensor:
        query = key = self.with_pos_embed(src, pos)
        src2 = self.self_attn(
            query, key, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask, need_weights=False
        )[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ) -> Tensor:
        src2 = self.norm1(src)
        query = key = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(
            query, key, value=src2, attn_mask=src_mask, key_padding_mask=src_key_padding_mask, need_weights=False
        )[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ) -> Tensor:
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    @staticmethod
    def with_pos_embed(tensor: Tensor, pos: Optional[Tensor]) -> Tensor:
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        target: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ) -> Tensor:
        query = key = self.with_pos_embed(target, query_pos)
        target2 = self.self_attn(
            query, key, value=target, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False
        )[0]
        target = target + self.dropout1(target2)
        target = self.norm1(target)
        target2 = self.multihead_attn(
            query=self.with_pos_embed(target, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )[0]
        target = target + self.dropout2(target2)
        target = self.norm2(target)
        target2 = self.linear2(self.dropout(self.activation(self.linear1(target))))
        target = target + self.dropout3(target2)
        target = self.norm3(target)
        return target

    def forward_pre(
        self,
        target: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ) -> Tensor:
        target2 = self.norm1(target)
        query = key = self.with_pos_embed(target2, query_pos)
        target2 = self.self_attn(
            query, key, value=target2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False
        )[0]
        target = target + self.dropout1(target2)
        target2 = self.norm2(target)
        target2 = self.multihead_attn(
            query=self.with_pos_embed(target2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )[0]
        target = target + self.dropout2(target2)
        target2 = self.norm3(target)
        target2 = self.linear2(self.dropout(self.activation(self.linear1(target2))))
        target = target + self.dropout3(target2)
        return target

    def forward(
        self,
        target: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ) -> Tensor:
        if self.normalize_before:
            return self.forward_pre(
                target,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
            )
        return self.forward_post(
            target,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            pos=pos,
            query_pos=query_pos,
        )


def build_transformer(
    *,
    hidden_dim: int,
    nheads: int,
    dim_feedforward: int,
    tr_enc_layers: int,
    tr_dec_layers: int,
    dropout: float = 0.1,
    pre_norm: bool = False,
    separate_image_conditioning: bool = False,
    image_gate_init: float = -2.0,
) -> Transformer:
    return Transformer(
        d_model=hidden_dim,
        dropout=dropout,
        nhead=nheads,
        dim_feedforward=dim_feedforward,
        num_encoder_layers=tr_enc_layers,
        num_decoder_layers=tr_dec_layers,
        normalize_before=pre_norm,
        return_intermediate_dec=True,
        separate_image_conditioning=separate_image_conditioning,
        image_gate_init=image_gate_init,
    )


def _get_clones(module: nn.Module, count: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(count)])


def _get_activation_fn(name: str):
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    if name == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {name}.")
