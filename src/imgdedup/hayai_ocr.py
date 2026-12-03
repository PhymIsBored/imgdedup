"""Self-contained PyTorch inference port of Hayai OCR v2.7 Supernova.

Multilingual (Japanese, Chinese, Korean, English) crop-level manga OCR using a
SigLIP2 NaFlex vision encoder, DSCProjector with bidirectional VisualCausalFlow,
and a GQA transformer decoder with 2D multimodal RoPE.

Loads pinned safetensors weights directly without `trust_remote_code`.
Upstream model:
    https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

HAYAI_REPO_ID = "JustANormalTinkerer/hayai-ocr-v2.7-supernova"
HAYAI_REVISION = "b00317ed69fccee5f787187d913fcf8a96f37f65"

# SigLIP2 NaFlex constants (`google/siglip2-base-patch16-naflex`)
_SIGLIP_HIDDEN = 768
_SIGLIP_INTERMEDIATE = 3072
_SIGLIP_LAYERS = 12
_SIGLIP_HEADS = 12
_SIGLIP_HEAD_DIM = _SIGLIP_HIDDEN // _SIGLIP_HEADS
_SIGLIP_PATCH = 16
_SIGLIP_POS_GRID = 16
_SIGLIP_LN_EPS = 1e-6

# Decoder constants
_DEC_Q_HEADS = 8
_DEC_KV_HEADS = 2
_DEC_HEAD_DIM = 64
_DEC_ROPE_THETA = 10_000.0
_DEC_DOWNSCALE = 2
_DEC_FLOW_HEADS = 8
_DEC_TEXT_ROPE_OFFSET = 64.0
_RMS_NORM_EPS = 1e-6
_MAX_NEW_TOKENS = 128

# Preprocessing constants
_MIN_PATCHES = 64
_MAX_SCALE = 4.0


def _naflex_target_size(height: int, width: int, budget: int) -> tuple[int, int]:
    """Binary search for largest scale <= _MAX_SCALE fitting `budget` patches."""
    eps = 1e-5
    patch = _SIGLIP_PATCH

    def scaled(scale: float, size: int) -> int:
        return max(patch, int(math.ceil(size * scale / patch)) * patch)

    def search(low: float, high: float, cap: int) -> float:
        while high - low >= eps:
            mid = 0.5 * (low + high)
            patches = (scaled(mid, height) // patch) * (scaled(mid, width) // patch)
            if patches <= cap:
                low = mid
            else:
                high = mid
        return low

    scale = search(eps, _MAX_SCALE, budget)
    if (scaled(scale, height) // patch) * (scaled(scale, width) // patch) < _MIN_PATCHES:
        scale = search(scale, 100.0, min(_MIN_PATCHES, budget))
    return scaled(scale, height), scaled(scale, width)


def select_patch_budget(height: int, width: int) -> int:
    """Upstream `_select_best_max_patches` adaptive NaFlex patch budget per crop."""
    patch = _SIGLIP_PATCH
    crop_h = float(max(height, 1))
    crop_w = float(max(width, 1))

    def tier(cap: int) -> tuple[int, float]:
        th, tw = _naflex_target_size(height, width, cap)
        patches = (th // patch) * (tw // patch)
        scale = min(th / crop_h, tw / crop_w)
        return patches, scale

    n128, s128 = tier(128)
    n192, s192 = tier(192)
    n256, s256 = tier(256)
    n384, s384 = tier(384)
    n512, _ = tier(512)

    if n128 == n512:
        return 128

    aspect = max(crop_h, crop_w) / min(crop_h, crop_w)
    wide = crop_w / crop_h
    square = 0.77 <= wide <= 1.30
    horizontal = wide > 1.30

    if not square and (
        (not horizontal and s128 >= 1.65 and aspect < 3.8)
        or (horizontal and s128 >= 2.35 and aspect < 3.2)
    ):
        return 128

    if not square and (
        s384 < 1.05
        or (aspect >= 5.5 and s384 < 1.55)
        or (aspect >= 7.5 and s384 < 2.00)
    ):
        return 512

    if n384 > n256 and (
        s256 < 1.28
        or (square and s256 < 2.20)
        or (horizontal and s256 < 1.45)
        or (aspect >= 3.8 and s256 < 1.75)
        or (aspect >= 5.0 and s256 < 2.20)
    ):
        return 384

    if n192 == n128:
        return 128
    if n256 == n192:
        return 192
    if not square and (
        (not horizontal and s192 >= 1.55 and aspect < 3.6)
        or (horizontal and s192 >= 1.85 and aspect < 3.0)
    ):
        return 192
    return 256


@dataclass(frozen=True, slots=True)
class HayaiConfig:
    vocab_size: int
    d_model: int
    d_vision: int
    d_ffn: int
    n_layers: int
    n_vision_layers: int
    downscale_factor: int
    num_ids_classes: int

    @classmethod
    def from_json(cls, path: Path) -> "HayaiConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        cfg = cls(
            vocab_size=int(raw["vocab_size"]),
            d_model=int(raw["d_model"]),
            d_vision=int(raw["d_vision"]),
            d_ffn=int(raw["d_ffn"]),
            n_layers=int(raw["n_layers"]),
            n_vision_layers=int(raw["n_vision_layers"]),
            downscale_factor=int(raw["downscale_factor"]),
            num_ids_classes=int(raw.get("num_ids_classes", 0)),
        )
        if cfg.vocab_size <= 0 or cfg.n_layers <= 0:
            raise ValueError(f"Invalid Hayai config: {cfg}")
        if cfg.d_vision != _SIGLIP_HIDDEN:
            raise ValueError(f"Unsupported Hayai d_vision={cfg.d_vision}")
        if cfg.d_model != _DEC_Q_HEADS * _DEC_HEAD_DIM:
            raise ValueError(f"Unsupported Hayai d_model={cfg.d_model}")
        if cfg.n_vision_layers != _SIGLIP_LAYERS:
            raise ValueError(f"Unsupported Hayai n_vision_layers={cfg.n_vision_layers}")
        if cfg.downscale_factor != _DEC_DOWNSCALE:
            raise ValueError(f"Unsupported Hayai downscale_factor={cfg.downscale_factor}")
        return cfg


def _build_hayai_modules():
    """Define PyTorch modules lazily so base CPU environments never import torch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _inv_freq(d_axis: int, theta: float, device: torch.device) -> torch.Tensor:
        dims = torch.arange(0, d_axis, 2, device=device, dtype=torch.float32)
        return torch.exp(-(dims / float(d_axis)) * math.log(theta))

    def _apply_rotary_emb(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        # x: (B, S, H, D) -> pairs (B, S, H, D/2, 2); cos/sin: (B|1, S, D/2) -> (B|1, S, 1, D/2)
        c = cos.unsqueeze(2)
        s = sin.unsqueeze(2)
        even = x_f[..., 0::2]
        odd = x_f[..., 1::2]
        rot_even = even * c - odd * s
        rot_odd = even * s + odd * c
        out = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
        return out.to(orig_dtype)

    def _additive_mask(valid_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # valid_mask: (B, K) bool where True = valid key
        neg = torch.finfo(dtype).min
        bias = torch.zeros(valid_mask.shape, device=valid_mask.device, dtype=dtype)
        bias = bias.masked_fill(~valid_mask, neg)
        return bias.unsqueeze(1).unsqueeze(1)

    class RmsNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            x_f = x.float()
            var = x_f.pow(2).mean(dim=-1, keepdim=True)
            out = self.weight.float() * x_f * torch.rsqrt(var + _RMS_NORM_EPS)
            return out.to(orig_dtype)

    class VisionEmbeddings(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embedding = nn.Linear(3 * _SIGLIP_PATCH * _SIGLIP_PATCH, _SIGLIP_HIDDEN)
            self.position_embedding = nn.Embedding(
                _SIGLIP_POS_GRID * _SIGLIP_POS_GRID, _SIGLIP_HIDDEN
            )

        def forward(
            self,
            pixel_values: torch.Tensor,
            spatial_shapes: list[tuple[int, int]],
        ) -> torch.Tensor:
            patch_embeds = self.patch_embedding(pixel_values)
            patches = pixel_values.shape[1]
            pos_grid = (
                self.position_embedding.weight.view(
                    _SIGLIP_POS_GRID, _SIGLIP_POS_GRID, _SIGLIP_HIDDEN
                )
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
            )
            pos_list: list[torch.Tensor] = []
            for h_p, w_p in spatial_shapes:
                resized = (
                    F.interpolate(
                        pos_grid,
                        size=(h_p, w_p),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
                    .to(patch_embeds.dtype)
                    .reshape(_SIGLIP_HIDDEN, h_p * w_p)
                    .transpose(0, 1)
                )
                pad_n = patches - h_p * w_p
                if pad_n > 0:
                    resized = F.pad(resized, (0, 0, 0, pad_n))
                pos_list.append(resized)
            return patch_embeds + torch.stack(pos_list, dim=0)

    class VisionAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(_SIGLIP_HIDDEN, _SIGLIP_HIDDEN)
            self.k_proj = nn.Linear(_SIGLIP_HIDDEN, _SIGLIP_HIDDEN)
            self.v_proj = nn.Linear(_SIGLIP_HIDDEN, _SIGLIP_HIDDEN)
            self.out_proj = nn.Linear(_SIGLIP_HIDDEN, _SIGLIP_HIDDEN)

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            b, s, _ = x.shape
            q = self.q_proj(x).view(b, s, _SIGLIP_HEADS, _SIGLIP_HEAD_DIM).transpose(1, 2)
            k = self.k_proj(x).view(b, s, _SIGLIP_HEADS, _SIGLIP_HEAD_DIM).transpose(1, 2)
            v = self.v_proj(x).view(b, s, _SIGLIP_HEADS, _SIGLIP_HEAD_DIM).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
            attn = attn.transpose(1, 2).contiguous().view(b, s, _SIGLIP_HIDDEN)
            return self.out_proj(attn)

    class VisionMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(_SIGLIP_HIDDEN, _SIGLIP_INTERMEDIATE)
            self.fc2 = nn.Linear(_SIGLIP_INTERMEDIATE, _SIGLIP_HIDDEN)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))

    class VisionEncoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_norm1 = nn.LayerNorm(_SIGLIP_HIDDEN, eps=_SIGLIP_LN_EPS)
            self.self_attn = VisionAttention()
            self.layer_norm2 = nn.LayerNorm(_SIGLIP_HIDDEN, eps=_SIGLIP_LN_EPS)
            self.mlp = VisionMlp()

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            x = x + self.self_attn(self.layer_norm1(x), attention_mask)
            x = x + self.mlp(self.layer_norm2(x))
            return x

    class VisionEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([VisionEncoderLayer() for _ in range(_SIGLIP_LAYERS)])

    class Siglip2VisionModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = VisionEmbeddings()
            self.encoder = VisionEncoder()
            self.post_layernorm = nn.LayerNorm(_SIGLIP_HIDDEN, eps=_SIGLIP_LN_EPS)

        def forward(
            self,
            pixel_values: torch.Tensor,
            spatial_shapes: list[tuple[int, int]],
            attention_mask: torch.Tensor | None,
        ) -> tuple[list[torch.Tensor], torch.Tensor]:
            states: list[torch.Tensor] = []
            h = self.embeddings(pixel_values, spatial_shapes)
            for layer in self.encoder.layers:
                states.append(h)
                h = layer(h, attention_mask)
            return states, self.post_layernorm(h)

    class VisionWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = Siglip2VisionModel()

    class CausalFlow(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.norm = RmsNorm(d_model)
            self.wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.wo = nn.Linear(d_model, d_model, bias=False)
            self.flow_gate = nn.Parameter(torch.zeros(d_model))

        def _dual_causal_mask(
            self,
            merged: list[tuple[int, int]],
            length: int,
            device: torch.device,
            dtype: torch.dtype,
        ) -> torch.Tensor:
            rows = len(merged)
            half = _DEC_FLOW_HEADS // 2
            neg = float("-inf")
            q_idx = torch.arange(length, device=device)
            k_idx = torch.arange(length, device=device)
            masks: list[torch.Tensor] = []
            for h_m, w_m in merged:
                hh = max(h_m, 1)
                ww = max(w_m, 1)
                valid = hh * ww
                # Row-major causal
                horiz_ok = ((q_idx[:, None] >= k_idx[None, :]) & (k_idx[None, :] < valid)) | (
                    (q_idx[:, None] >= valid) & (k_idx[None, :] == 0)
                )
                # Right-to-left column-major causal (vertical manga reading order)
                rank = (ww - 1 - (q_idx % ww)) * hh + (q_idx // ww)
                vert_ok = ((rank[:, None] >= rank[None, :]) & (k_idx[None, :] < valid)) | (
                    (q_idx[:, None] >= valid) & (k_idx[None, :] == 0)
                )
                m_h = torch.where(horiz_ok, 0.0, neg).to(dtype)
                m_v = torch.where(vert_ok, 0.0, neg).to(dtype)
                masks.append(torch.stack((m_h, m_v), dim=0))  # (2, L, L)
            stacked = torch.stack(masks, dim=0)  # (B, 2, L, L)
            return (
                stacked.unsqueeze(2)
                .expand(rows, 2, half, length, length)
                .reshape(rows, _DEC_FLOW_HEADS, length, length)
            )

        def forward(
            self,
            tokens: torch.Tensor,
            merged: list[tuple[int, int]],
        ) -> torch.Tensor:
            b, length, d_model = tokens.shape
            head_dim = d_model // _DEC_FLOW_HEADS
            qkv = (
                self.wqkv(self.norm(tokens))
                .view(b, length, 3, _DEC_FLOW_HEADS, head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            mask = self._dual_causal_mask(merged, length, tokens.device, tokens.dtype)
            attended = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=mask)
            attended = attended.transpose(1, 2).contiguous().view(b, length, d_model)
            return tokens + self.wo(attended) * self.flow_gate

    class Projector(nn.Module):
        def __init__(self, d_vision: int, d_model: int) -> None:
            super().__init__()
            unshuffled = d_vision * _DEC_DOWNSCALE * _DEC_DOWNSCALE
            self.norm = nn.LayerNorm(unshuffled)
            self.mlp = nn.Sequential(
                nn.Linear(unshuffled, d_model, bias=False),
                nn.GELU(approximate="none"),
                nn.Linear(d_model, d_model, bias=False),
            )
            self.dw_weight = nn.Parameter(torch.zeros(9, d_model))
            self.dw_bias = nn.Parameter(torch.zeros(d_model))
            self.causal_flow = CausalFlow(d_model)
            self.out_norm = RmsNorm(d_model)

        def _mix(
            self,
            tokens: torch.Tensor,
            merged: list[tuple[int, int]],
        ) -> torch.Tensor:
            b, length, d_model = tokens.shape
            indices: list[int] = []
            for row, (h_m, w_m) in enumerate(merged):
                last_y = max(h_m - 1, 0)
                last_x = max(w_m - 1, 0)
                wm = max(w_m, 1)
                base = row * length
                for tok in range(length):
                    y, x = divmod(tok, wm)
                    ys = (max(y - 1, 0), min(y, last_y), min(y + 1, last_y))
                    xs = (max(x - 1, 0), min(x, last_x), min(x + 1, last_x))
                    for sy in ys:
                        for sx in xs:
                            indices.append(base + sy * w_m + sx)
            idx_t = torch.tensor(indices, device=tokens.device, dtype=torch.long)
            neighbours = tokens.reshape(b * length, d_model).index_select(0, idx_t).view(
                b, length, 9, d_model
            )
            filtered = (neighbours * self.dw_weight).sum(dim=2) + self.dw_bias
            return neighbours[:, :, 4, :] + filtered

        def forward(
            self,
            visual_features: torch.Tensor,
            spatial_shapes: list[tuple[int, int]],
        ) -> tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor]:
            r = _DEC_DOWNSCALE
            b, patches, d_vision = visual_features.shape
            merged = [((h + r - 1) // r, (w + r - 1) // r) for h, w in spatial_shapes]
            length = max(1, max(mh * mw for mh, mw in merged))

            indices: list[int] = []
            for row, ((h_p, w_p), (_, mw)) in enumerate(zip(spatial_shapes, merged)):
                mw_safe = max(mw, 1)
                base = row * patches
                for tok in range(length):
                    y, x = divmod(tok, mw_safe)
                    for dy in range(r):
                        sy = max(0, min(y * r + dy, h_p - 1))
                        for dx in range(r):
                            sx = max(0, min(x * r + dx, w_p - 1))
                            indices.append(base + sy * w_p + sx)

            idx_t = torch.tensor(indices, device=visual_features.device, dtype=torch.long)
            tokens = (
                visual_features.reshape(b * patches, d_vision)
                .index_select(0, idx_t)
                .view(b, length, r * r, d_vision)
                .transpose(2, 3)
                .reshape(b, length, d_vision * r * r)
            )
            tokens = self.mlp(self.norm(tokens))
            tokens = self._mix(tokens, merged)
            tokens = self.causal_flow(tokens, merged)
            return self.out_norm(tokens), merged, idx_t

    class DepthFusion(nn.Module):
        def __init__(self, cfg: HayaiConfig) -> None:
            super().__init__()
            self.norms = nn.ModuleList([RmsNorm(cfg.d_vision) for _ in range(cfg.n_vision_layers)])
            self.wo = nn.Linear(cfg.d_vision, cfg.d_model, bias=False)
            self.gamma = nn.Parameter(torch.zeros(cfg.n_layers, cfg.d_model))
            self.depth_logits = nn.Parameter(torch.zeros(cfg.n_layers, cfg.n_vision_layers))

        def forward(
            self,
            states: list[torch.Tensor],
            blocks: torch.Tensor,
            length: int,
        ) -> torch.Tensor:
            r2 = _DEC_DOWNSCALE * _DEC_DOWNSCALE
            projected: list[torch.Tensor] = []
            for norm, state in zip(self.norms, states):
                b, p, d_v = state.shape
                pooled = (
                    state.reshape(b * p, d_v)
                    .index_select(0, blocks)
                    .view(b, length, r2, d_v)
                    .mean(dim=2)
                )
                projected.append(self.wo(norm(pooled)))
            stacked = torch.stack(projected, dim=0)  # (L_vis, B, T, D)
            alpha = F.softmax(self.depth_logits.float(), dim=-1).to(stacked.dtype)
            mixed = torch.einsum("jl,lbnd->jbnd", alpha, stacked)
            return mixed * self.gamma[:, None, None, :]

    class SwiGlu(nn.Module):
        def __init__(self, d_model: int, d_ffn: int) -> None:
            super().__init__()
            self.w_gate = nn.Linear(d_model, d_ffn, bias=False)
            self.w_up = nn.Linear(d_model, d_ffn, bias=False)
            self.w_down = nn.Linear(d_ffn, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    class GroupedQueryAttention(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.w_q = nn.Linear(d_model, _DEC_Q_HEADS * _DEC_HEAD_DIM, bias=False)
            self.w_k = nn.Linear(d_model, _DEC_KV_HEADS * _DEC_HEAD_DIM, bias=False)
            self.w_v = nn.Linear(d_model, _DEC_KV_HEADS * _DEC_HEAD_DIM, bias=False)
            self.w_o = nn.Linear(_DEC_Q_HEADS * _DEC_HEAD_DIM, d_model, bias=False)
            self.q_norm = RmsNorm(_DEC_HEAD_DIM)
            self.k_norm = RmsNorm(_DEC_HEAD_DIM)
            self._repeat = _DEC_Q_HEADS // _DEC_KV_HEADS

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: torch.Tensor | None,
            rope: tuple[torch.Tensor, torch.Tensor],
            past_kv: tuple[torch.Tensor, torch.Tensor] | None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            b, s, _ = x.shape
            cos, sin = rope
            q = _apply_rotary_emb(
                self.q_norm(self.w_q(x).view(b, s, _DEC_Q_HEADS, _DEC_HEAD_DIM)), cos, sin
            ).transpose(1, 2)
            k = _apply_rotary_emb(
                self.k_norm(self.w_k(x).view(b, s, _DEC_KV_HEADS, _DEC_HEAD_DIM)), cos, sin
            ).transpose(1, 2)
            v = self.w_v(x).view(b, s, _DEC_KV_HEADS, _DEC_HEAD_DIM).transpose(1, 2)

            if past_kv is not None:
                k = torch.cat((past_kv[0], k), dim=2)
                v = torch.cat((past_kv[1], v), dim=2)
            present = (k, v)

            k_exp = k.repeat_interleave(self._repeat, dim=1)
            v_exp = v.repeat_interleave(self._repeat, dim=1)
            attn = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attention_mask)
            attn = attn.transpose(1, 2).contiguous().view(b, s, _DEC_Q_HEADS * _DEC_HEAD_DIM)
            return self.w_o(attn), present

    class DecoderLayer(nn.Module):
        def __init__(self, d_model: int, d_ffn: int) -> None:
            super().__init__()
            self.attn_norm = RmsNorm(d_model)
            self.attn = GroupedQueryAttention(d_model)
            self.ffn_norm = RmsNorm(d_model)
            self.ffn = SwiGlu(d_model, d_ffn)
            self.attn_res_scale = nn.Parameter(torch.ones(d_model))
            self.ffn_res_scale = nn.Parameter(torch.ones(d_model))

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: torch.Tensor | None,
            rope: tuple[torch.Tensor, torch.Tensor],
            past_kv: tuple[torch.Tensor, torch.Tensor] | None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            attn_out, present = self.attn(self.attn_norm(x), attention_mask, rope, past_kv)
            x = x + self.attn_res_scale * attn_out
            x = x + self.ffn_res_scale * self.ffn(self.ffn_norm(x))
            return x, present

    class Decoder(nn.Module):
        def __init__(self, cfg: HayaiConfig) -> None:
            super().__init__()
            self.projector = Projector(cfg.d_vision, cfg.d_model)
            self.depth_fusion = DepthFusion(cfg)
            self.token_embeddings = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.layers = nn.ModuleList(
                [DecoderLayer(cfg.d_model, cfg.d_ffn) for _ in range(cfg.n_layers)]
            )
            self.final_norm = RmsNorm(cfg.d_model)
            self.output_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        def last_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return self.output_head(self.final_norm(hidden[:, -1, :]))

    class HayaiNet(nn.Module):
        def __init__(self, cfg: HayaiConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.vision_encoder = VisionWrapper()
            self.decoder = Decoder(cfg)
            self.register_buffer("_text_rope_cos", torch.empty(0), persistent=False)
            self.register_buffer("_text_rope_sin", torch.empty(0), persistent=False)

        def init_rope(self, device: torch.device) -> None:
            inv_f = _inv_freq(_DEC_HEAD_DIM // 2, _DEC_ROPE_THETA, device)
            pos = (
                torch.arange(_MAX_NEW_TOKENS + 1, device=device, dtype=torch.float32)
                + _DEC_TEXT_ROPE_OFFSET
            ).unsqueeze(1) @ inv_f.unsqueeze(0)
            angles = torch.cat((pos, pos), dim=-1)
            self._text_rope_cos = angles.cos()
            self._text_rope_sin = angles.sin()

        def _visual_rope(self, h_m: int, w_m: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
            inv_f = _inv_freq(_DEC_HEAD_DIM // 2, _DEC_ROPE_THETA, device)
            gy = torch.arange(h_m, device=device, dtype=torch.float32).unsqueeze(1) @ inv_f.unsqueeze(0)
            gx = torch.arange(w_m, device=device, dtype=torch.float32).unsqueeze(1) @ inv_f.unsqueeze(0)
            gy = gy.unsqueeze(1).expand(h_m, w_m, -1)
            gx = gx.unsqueeze(0).expand(h_m, w_m, -1)
            angles = torch.cat((gy, gx), dim=-1).reshape(h_m * w_m, -1)
            return angles.cos(), angles.sin()

        @torch.inference_mode()
        def generate_batch(
            self,
            crops_pv: list[torch.Tensor],
            spatial_shapes: list[tuple[int, int]],
            bos_id: int,
            eos_id: int,
            pad_id: int,
            max_new_tokens: int = _MAX_NEW_TOKENS,
        ) -> tuple[list[list[int]], list[float]]:
            """Greedy decode a batch of preprocessed crops; returns `(token_ids, mean_probs)`."""
            device = self.decoder.token_embeddings.weight.device
            dtype = self.decoder.token_embeddings.weight.dtype
            if self._text_rope_cos.numel() == 0 or self._text_rope_cos.device != device:
                self.init_rope(device)

            rows = len(crops_pv)
            lengths = [h * w for h, w in spatial_shapes]
            max_patches = max(lengths)
            padded = [
                F.pad(pv, (0, 0, 0, max_patches - length)) if length < max_patches else pv
                for pv, length in zip(crops_pv, lengths)
            ]
            pixel_values = torch.stack(padded, dim=0).to(device=device, dtype=dtype)

            enc_key_mask: torch.Tensor | None = None
            if any(length < max_patches for length in lengths):
                valid = torch.arange(max_patches, device=device).unsqueeze(0) < torch.tensor(
                    lengths, device=device
                ).unsqueeze(1)
                enc_key_mask = _additive_mask(valid, dtype)

            enc_states, vis_feat = self.vision_encoder.vision_model(
                pixel_values, spatial_shapes, enc_key_mask
            )
            vis_emb, merged, blocks = self.decoder.projector(vis_feat, spatial_shapes)
            m_vision = vis_emb.shape[1]
            depth_res = self.decoder.depth_fusion(enc_states, blocks, m_vision)

            bos = torch.full((rows, 1), bos_id, device=device, dtype=torch.long)
            hidden = torch.cat((vis_emb, self.decoder.token_embeddings(bos)), dim=1)
            total_len = m_vision + 1

            # Block-causal prefill mask
            prefill_mask = torch.zeros((total_len, total_len), device=device, dtype=dtype)
            prefill_mask[:m_vision, m_vision] = float("-inf")
            prefill_mask = prefill_mask.unsqueeze(0).unsqueeze(0)

            merged_lens = [mh * mw for mh, mw in merged]
            vis_key_mask: torch.Tensor | None = None
            if any(ml < m_vision for ml in merged_lens):
                v_valid = torch.arange(m_vision, device=device).unsqueeze(0) < torch.tensor(
                    merged_lens, device=device
                ).unsqueeze(1)
                vis_key_mask = _additive_mask(v_valid, dtype)

            def _step_key_mask(n_text: int) -> torch.Tensor | None:
                if vis_key_mask is None:
                    return None
                zeros = torch.zeros((rows, 1, 1, n_text), device=device, dtype=dtype)
                return torch.cat((vis_key_mask, zeros), dim=3)

            km0 = _step_key_mask(1)
            if km0 is not None:
                prefill_mask = prefill_mask + km0

            cos_list: list[torch.Tensor] = []
            sin_list: list[torch.Tensor] = []
            for mh, mw in merged:
                vc, vs = self._visual_rope(mh, mw, device)
                pad_rows = m_vision - mh * mw
                if pad_rows > 0:
                    pc = torch.ones((pad_rows, _DEC_HEAD_DIM // 2), device=device, dtype=torch.float32)
                    ps = torch.zeros((pad_rows, _DEC_HEAD_DIM // 2), device=device, dtype=torch.float32)
                    cos_list.append(torch.cat((vc, pc, self._text_rope_cos[0:1]), dim=0))
                    sin_list.append(torch.cat((vs, ps, self._text_rope_sin[0:1]), dim=0))
                else:
                    cos_list.append(torch.cat((vc, self._text_rope_cos[0:1]), dim=0))
                    sin_list.append(torch.cat((vs, self._text_rope_sin[0:1]), dim=0))
            cos = torch.stack(cos_list, dim=0)
            sin = torch.stack(sin_list, dim=0)

            caches: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx, layer in enumerate(self.decoder.layers):
                hidden = torch.cat(
                    (hidden[:, :m_vision, :] + depth_res[idx], hidden[:, m_vision:, :]),
                    dim=1,
                )
                hidden, present = layer(hidden, prefill_mask, (cos, sin), None)
                caches.append(present)

            logits = self.decoder.last_logits(hidden)
            probs0 = F.softmax(logits.float(), dim=-1)
            max_p0, first_toks_t = probs0.max(dim=-1)
            first_toks = first_toks_t.tolist()
            first_probs = max_p0.tolist()

            stop_set = {eos_id, pad_id}
            finished = [tok in stop_set for tok in first_toks]
            tokens: list[list[int]] = [[] if done else [tok] for tok, done in zip(first_toks, finished)]
            prob_sums: list[float] = [0.0 if done else float(p) for p, done in zip(first_probs, finished)]

            for step in range(1, max_new_tokens):
                if all(finished):
                    break
                cur_ids = [t[-1] if t else eos_id for t in tokens]
                cur_t = torch.tensor(cur_ids, device=device, dtype=torch.long).unsqueeze(1)
                hidden = self.decoder.token_embeddings(cur_t)
                c_step = self._text_rope_cos[step : step + 1].unsqueeze(0)
                s_step = self._text_rope_sin[step : step + 1].unsqueeze(0)
                s_mask = _step_key_mask(step + 1)
                for idx, layer in enumerate(self.decoder.layers):
                    hidden, present = layer(hidden, s_mask, (c_step, s_step), caches[idx])
                    caches[idx] = present
                step_logits = self.decoder.last_logits(hidden)
                step_probs = F.softmax(step_logits.float(), dim=-1)
                sp_max, next_t = step_probs.max(dim=-1)
                next_ids = next_t.tolist()
                next_ps = sp_max.tolist()
                for row, (nt, np_val) in enumerate(zip(next_ids, next_ps)):
                    if finished[row]:
                        continue
                    if nt in stop_set:
                        finished[row] = True
                    else:
                        tokens[row].append(nt)
                        prob_sums[row] += float(np_val)

            mean_probs = [
                (prob_sums[i] / len(tokens[i])) if tokens[i] else 0.0
                for i in range(rows)
            ]
            return tokens, mean_probs

    return HayaiNet


def preprocess_hayai_crop(rgb: np.ndarray) -> tuple[Any, tuple[int, int]]:
    """Preprocess an RGB crop numpy array into NaFlex patch tensor + `(patch_h, patch_w)`."""
    import torch

    if rgb.ndim != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError("Empty crop passed to Hayai OCR")
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    budget = select_patch_budget(h, w)
    th, tw = _naflex_target_size(h, w, budget)
    ph, pw = th // _SIGLIP_PATCH, tw // _SIGLIP_PATCH

    if h != th or w != tw:
        pil = Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.BILINEAR)
        arr = np.asarray(pil, dtype=np.uint8)
    else:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)

    # (H, W, 3) -> (ph, 16, pw, 16, 3) -> (ph, pw, 16, 16, 3) -> (ph*pw, 768) in [-1, 1]
    t = torch.from_numpy(arr.copy())
    t = (
        t.view(ph, _SIGLIP_PATCH, pw, _SIGLIP_PATCH, 3)
        .permute(0, 2, 1, 3, 4)
        .reshape(ph * pw, -1)
        .float()
        .mul_(2.0 / 255.0)
        .sub_(1.0)
    )
    return t, (ph, pw)


class HayaiOcrRecognizer:
    """High-level inference wrapper for `JustANormalTinkerer/hayai-ocr-v2.7-supernova`."""

    def __init__(
        self,
        *,
        device: str = "auto",
        repo_id: str = HAYAI_REPO_ID,
        revision: str = HAYAI_REVISION,
        batch_size: int = 16,
    ) -> None:
        self.requested_device = device
        self.repo_id = repo_id
        self.revision = revision
        self.batch_size = max(1, int(batch_size))
        self.resolved_device: str = "cpu"
        self._net: Any = None
        self._tokenizer: Any = None
        self._bos_id: int = 0
        self._eos_id: int = 0
        self._pad_id: int = 0
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._net is not None

    def load(self) -> None:
        if self._net is not None:
            return
        if self._load_error is not None:
            raise RuntimeError(self._load_error)

        try:
            import torch
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from tokenizers import Tokenizer

            from imgdedup.verify_dl import (
                check_dl_device_available,
                dl_device_info,
                validate_dl_device,
            )

            cfg_path = Path(
                hf_hub_download(self.repo_id, "config.json", revision=self.revision)
            )
            weights_path = Path(
                hf_hub_download(self.repo_id, "model.safetensors", revision=self.revision)
            )
            tok_path = Path(
                hf_hub_download(self.repo_id, "tokenizer.json", revision=self.revision)
            )

            cfg = HayaiConfig.from_json(cfg_path)
            tok = Tokenizer.from_file(str(tok_path))
            bos_id = tok.token_to_id("<bos>")
            eos_id = tok.token_to_id("<eos>")
            pad_id = tok.token_to_id("<pad>")
            if bos_id is None or eos_id is None or pad_id is None:
                raise RuntimeError("Hayai tokenizer missing <bos>/<eos>/<pad> special tokens")

            req_dev = validate_dl_device(self.requested_device)
            if req_dev == "auto":
                dev = dl_device_info()[0]
            else:
                ok, reason = check_dl_device_available(req_dev)
                if not ok:
                    raise RuntimeError(reason)
                dev = req_dev
            self.resolved_device = dev
            torch_dev = torch.device(dev)

            use_bf16 = dev.startswith("cuda") and bool(
                getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            )
            dtype = torch.bfloat16 if use_bf16 else torch.float32

            HayaiNet = _build_hayai_modules()
            net = HayaiNet(cfg)
            state = load_file(str(weights_path), device="cpu")
            missing, unexpected = net.load_state_dict(state, strict=False)
            if missing:
                raise RuntimeError(f"Hayai checkpoint missing required weights: {missing[:5]}")
            allowed_unused_prefixes = (
                "vision_encoder.vision_model.head.",
                "decoder.ids_norm.",
                "decoder.ids_head.",
            )
            bad_unexpected = [
                k for k in unexpected if not k.startswith(allowed_unused_prefixes)
            ]
            if bad_unexpected:
                raise RuntimeError(f"Hayai checkpoint has unexpected keys: {bad_unexpected[:5]}")

            net.eval()
            net.to(device=torch_dev, dtype=dtype)
            net.init_rope(torch_dev)

            self._net = net
            self._tokenizer = tok
            self._bos_id = int(bos_id)
            self._eos_id = int(eos_id)
            self._pad_id = int(pad_id)
        except Exception as exc:
            self._load_error = f"Failed to load Hayai OCR ({self.repo_id}): {exc}"
            raise RuntimeError(self._load_error) from exc

    def unload(self) -> None:
        """Release model weights and clear GPU cache if applicable."""
        self._net = None
        self._tokenizer = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def recognize_crops(self, crops_rgb: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        """Recognize text for a sequence of RGB crop arrays; returns `[(text, confidence), ...]`."""
        if not crops_rgb:
            return []
        self.load()
        assert self._net is not None and self._tokenizer is not None

        from imgdedup.verify_dl import _clear_cuda_cache, _is_oom_error

        prepped: list[tuple[Any, tuple[int, int]] | None] = []
        for crop in crops_rgb:
            try:
                prepped.append(preprocess_hayai_crop(crop))
            except Exception:
                prepped.append(None)

        results: list[tuple[str, float]] = [("", 0.0)] * len(crops_rgb)
        valid_indices = [i for i, p in enumerate(prepped) if p is not None]
        if not valid_indices:
            return results

        # Sort by patch count so crops of similar size batch together with minimal padding
        valid_indices.sort(
            key=lambda i: prepped[i][1][0] * prepped[i][1][1]  # type: ignore[index]
        )

        pos = 0
        cur_bs = self.batch_size
        while pos < len(valid_indices):
            chunk_idx = valid_indices[pos : pos + cur_bs]
            chunk_pv = [prepped[i][0] for i in chunk_idx]  # type: ignore[index]
            chunk_shapes = [prepped[i][1] for i in chunk_idx]  # type: ignore[index]
            try:
                tok_lists, confs = self._net.generate_batch(
                    chunk_pv,
                    chunk_shapes,
                    self._bos_id,
                    self._eos_id,
                    self._pad_id,
                )
            except RuntimeError as exc:
                if _is_oom_error(exc) and cur_bs > 1:
                    _clear_cuda_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise

            stop_set = {self._eos_id, self._pad_id}
            for orig_i, toks, conf in zip(chunk_idx, tok_lists, confs):
                cleaned = [int(t) for t in toks if t not in stop_set]
                text = self._tokenizer.decode(cleaned, skip_special_tokens=True).strip()
                results[orig_i] = (text, float(conf))
            pos += len(chunk_idx)

        return results
