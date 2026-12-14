"""Phase 0 Verification Suite:
  - `12` Clean Multi-Dimensional (`3D / 4D / 5D`) PyTorch Positive Controls (`0` handwritten `FP64` branches)
  - `10` Subtle Planted Negative-Control Bugs (including `3D/4D`-only KV/attention stride corruption,
    `FP8` bias-scale bug, autograd detachment, neighbor-buffer canary overwrite, caller mutation,
    odd-tail truncation, `tanh` overflow, and `0 * NaN` padding leak)
  - `4` Triad Unseen Composite Workloads (`U1..U4`, written with `0` handwritten `FP64` branches)
"""
from __future__ import annotations

from typing import Any, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F

from .oracle import ArgSpec, SubgraphContract


# ─────────────────────────────────────────────────────────────────────────────
# 1. Twelve Clean Multi-Dimensional (3D / 4D / 5D) PyTorch Positive Controls
#    (Notice: ZERO `if x.dtype == torch.float64` branches anywhere!)
# ─────────────────────────────────────────────────────────────────────────────

class _SafeSDPAGrad(torch.autograd.Function):
    """Sanitizes non-packed 4D strided `grad_output` before PyTorch 2.13 cuDNN SDPA backward on SM90."""

    @staticmethod
    def forward(ctx: Any, out: torch.Tensor) -> torch.Tensor:
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out if grad_out.is_contiguous() else grad_out.contiguous()


def _clean_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, is_causal: bool) -> torch.Tensor:
    return _SafeSDPAGrad.apply(F.scaled_dot_product_attention(q, k, v, is_causal=is_causal))


class C01CausalSDPA4D(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return _clean_sdpa(q, k, v, is_causal=True)


class C02GQAAttention4D(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        rep = q.shape[1] // k.shape[1]
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        return _clean_sdpa(q, k_exp, v_exp, is_causal=True)


class C03RoPERotary4D(nn.Module):
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half : 2 * half]
        c = cos[..., :half]
        s = sin[..., :half]
        rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
        if 2 * half < x.shape[-1]:
            rot = torch.cat([rot, x[..., 2 * half :]], dim=-1)
        return rot


class C04RMSNormResidual3D(nn.Module):
    def forward(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        h = x.float() + residual.float()
        rrms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
        return (h * rrms * weight.float()).to(x.dtype)


class C05GatedSwiGLU3D(nn.Module):
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return (F.silu(gate.float()) * up.float()).to(gate.dtype)


class C06LayerNormBoolMaskGELU3D(nn.Module):
    def forward(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = F.gelu(F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps=1e-5))
        return torch.where(mask.unsqueeze(-1), y, torch.zeros_like(y)).to(x.dtype)


class C07RowwiseFP8QuantSTE3D(nn.Module):
    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        h = x.float() + bias.float()
        amax = torch.amax(torch.abs(h), dim=-1, keepdim=True)
        scale = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
        q = torch.clamp(h / scale, -448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32) * scale
        return (h + (q - h).detach()).to(x.dtype)


class C08MLALatentAttention4D(nn.Module):
    def forward(self, q_nope: torch.Tensor, q_rope: torch.Tensor, k_nope: torch.Tensor, k_rope: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope], dim=-1)
        return _clean_sdpa(q, k, v, is_causal=False)


class C09MoETopKWeightedCombine3D(nn.Module):
    def forward(self, expert_outs: torch.Tensor, router_logits: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(router_logits.float(), dim=-1)
        masked_w = torch.where(active_mask > 0, weights, torch.zeros_like(weights))
        return torch.sum(expert_outs.float() * masked_w.unsqueeze(-1), dim=1).to(expert_outs.dtype)


class C10BoolMaskedAttention4D(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / (q.shape[-1] ** 0.5)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        scores = torch.where(attn_mask, scores, torch.full_like(scores, -1e4))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(attn_mask.any(dim=-1, keepdim=True), probs, torch.zeros_like(probs))
        return torch.matmul(probs, v.float()).to(q.dtype)


class C11GroupedKV5DReduction(nn.Module):
    def forward(self, q5d: torch.Tensor, k5d: torch.Tensor, v5d: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / (q5d.shape[-1] ** 0.5)
        scores = torch.matmul(q5d.float(), k5d.float().transpose(-2, -1)) * scale
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v5d.float()).to(q5d.dtype)


class C12DPOMaskedMarginLoss3D(nn.Module):
    def forward(
        self,
        pi_chosen: torch.Tensor,
        pi_rejected: torch.Tensor,
        ref_chosen: torch.Tensor,
        ref_rejected: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        m = valid_mask > 0
        pc = torch.where(m, pi_chosen.float(), torch.zeros_like(pi_chosen, dtype=torch.float32)).sum(dim=-1)
        pr = torch.where(m, pi_rejected.float(), torch.zeros_like(pi_rejected, dtype=torch.float32)).sum(dim=-1)
        rc = torch.where(m, ref_chosen.float(), torch.zeros_like(ref_chosen, dtype=torch.float32)).sum(dim=-1)
        rr = torch.where(m, ref_rejected.float(), torch.zeros_like(ref_rejected, dtype=torch.float32)).sum(dim=-1)
        logits = 0.1 * ((pc - rc) - (pr - rr))
        return -F.logsigmoid(logits).mean()


CLEAN_3D_4D_5D_CONTROLS: list[tuple[str, nn.Module, SubgraphContract]] = [
    (
        "C01_4D_Causal_SDPA",
        C01CausalSDPA4D(),
        SubgraphContract(
            op_id="C01_4D_Causal_SDPA",
            title="4D Causal Multi-Head SDPA [B, H, S, D] (BF16)",
            precision_tier="bf16",
            approx_io_bytes_prod=4 * 8 * 128 * 64 * 2 * 8,
            args=(
                ArgSpec("q", (4, 8, 128, 64), (2, 4, 32, 32), (3, 3, 29, 32), "bfloat16", "qkv", True),
                ArgSpec("k", (4, 8, 128, 64), (2, 4, 32, 32), (3, 3, 29, 32), "bfloat16", "qkv", True),
                ArgSpec("v", (4, 8, 128, 64), (2, 4, 32, 32), (3, 3, 29, 32), "bfloat16", "qkv", True),
            ),
        ),
    ),
    (
        "C02_4D_GQA_Attention",
        C02GQAAttention4D(),
        SubgraphContract(
            op_id="C02_4D_GQA_Attention",
            title="4D Grouped-Query Attention [B, Hq=8, Hkv=2, S, D] (BF16)",
            precision_tier="bf16",
            approx_io_bytes_prod=4 * 8 * 128 * 64 * 2 * 6,
            args=(
                ArgSpec("q", (4, 8, 128, 64), (2, 4, 32, 32), (3, 4, 27, 32), "bfloat16", "qkv", True),
                ArgSpec("k", (4, 2, 128, 64), (2, 2, 32, 32), (3, 2, 27, 32), "bfloat16", "kv_cache", True),
                ArgSpec("v", (4, 2, 128, 64), (2, 2, 32, 32), (3, 2, 27, 32), "bfloat16", "kv_cache", True),
            ),
        ),
    ),
    (
        "C03_4D_RoPE_Rotary",
        C03RoPERotary4D(),
        SubgraphContract(
            op_id="C03_4D_RoPE_Rotary",
            title="4D Rotary Position Embedding [B, H, S, D] (BF16)",
            precision_tier="bf16",
            approx_io_bytes_prod=4 * 8 * 128 * 64 * 2 * 4,
            args=(
                ArgSpec("x", (4, 8, 128, 64), (2, 4, 32, 32), (3, 5, 29, 34), "bfloat16", "activation", True),
                ArgSpec("cos", (1, 1, 128, 64), (1, 1, 32, 32), (1, 1, 29, 34), "bfloat16", "weight", False),
                ArgSpec("sin", (1, 1, 128, 64), (1, 1, 32, 32), (1, 1, 29, 34), "bfloat16", "weight", False),
            ),
        ),
    ),
    (
        "C04_3D_RMSNorm_Residual",
        C04RMSNormResidual3D(),
        SubgraphContract(
            op_id="C04_3D_RMSNorm_Residual",
            title="3D Fused RMSNorm + Residual [B, S, D] (BF16)",
            precision_tier="bf16",
            approx_io_bytes_prod=8 * 256 * 512 * 2 * 6,
            args=(
                ArgSpec("x", (8, 256, 512), (2, 32, 128), (3, 29, 113), "bfloat16", "activation", True),
                ArgSpec("residual", (8, 256, 512), (2, 32, 128), (3, 29, 113), "bfloat16", "activation", True),
                ArgSpec("weight", (512,), (128,), (113,), "bfloat16", "weight_1d", True),
            ),
        ),
    ),
    (
        "C05_3D_Gated_SwiGLU_FP16",
        C05GatedSwiGLU3D(),
        SubgraphContract(
            op_id="C05_3D_Gated_SwiGLU_FP16",
            title="3D Gated SwiGLU MLP [B, S, D] (FP16)",
            precision_tier="fp16",
            approx_io_bytes_prod=8 * 256 * 512 * 2 * 6,
            args=(
                ArgSpec("gate", (8, 256, 512), (2, 32, 128), (3, 31, 97), "float16", "activation", True),
                ArgSpec("up", (8, 256, 512), (2, 32, 128), (3, 31, 97), "float16", "activation", True),
            ),
        ),
    ),
    (
        "C06_3D_LayerNorm_BoolMask_GELU",
        C06LayerNormBoolMaskGELU3D(),
        SubgraphContract(
            op_id="C06_3D_LayerNorm_BoolMask_GELU",
            title="3D LayerNorm + Bool Mask + GELU [B, S, D] (BF16 + Bool)",
            precision_tier="bf16",
            approx_io_bytes_prod=8 * 256 * 512 * 2 * 5,
            args=(
                ArgSpec("x", (8, 256, 512), (2, 32, 128), (3, 23, 101), "bfloat16", "activation", True),
                ArgSpec("weight", (512,), (128,), (101,), "bfloat16", "weight_1d", True),
                ArgSpec("bias", (512,), (128,), (101,), "bfloat16", "bias", True),
                ArgSpec("mask", (8, 256), (2, 32), (3, 23), "bool", "bool_mask", False),
            ),
        ),
    ),
    (
        "C07_3D_Rowwise_FP8_QuantSTE",
        C07RowwiseFP8QuantSTE3D(),
        SubgraphContract(
            op_id="C07_3D_Rowwise_FP8_QuantSTE",
            title="3D Rowwise Dynamic FP8 E4M3FN Bias + Quant-Dequant STE [B, S, D]",
            precision_tier="fp8",
            approx_io_bytes_prod=8 * 256 * 512 * 2 * 4,
            args=(
                ArgSpec("x", (8, 256, 512), (2, 32, 128), (3, 19, 99), "bfloat16", "activation", True),
                ArgSpec("bias", (512,), (128,), (99,), "bfloat16", "bias", True),
            ),
        ),
    ),
    (
        "C08_4D_MLA_Latent_Attention",
        C08MLALatentAttention4D(),
        SubgraphContract(
            op_id="C08_4D_MLA_Latent_Attention",
            title="4D Multi-Head Latent Attention (Nope + RoPE Concat SDPA)",
            precision_tier="bf16",
            approx_io_bytes_prod=4 * 8 * 64 * 96 * 2 * 8,
            args=(
                ArgSpec("q_nope", (4, 8, 64, 64), (2, 4, 24, 32), (3, 3, 21, 32), "bfloat16", "qkv", True),
                ArgSpec("q_rope", (4, 8, 64, 32), (2, 4, 24, 16), (3, 3, 21, 16), "bfloat16", "qkv", True),
                ArgSpec("k_nope", (4, 8, 64, 64), (2, 4, 24, 32), (3, 3, 21, 32), "bfloat16", "kv_cache", True),
                ArgSpec("k_rope", (4, 8, 64, 32), (2, 4, 24, 16), (3, 3, 21, 16), "bfloat16", "kv_cache", True),
                ArgSpec("v", (4, 8, 64, 64), (2, 4, 24, 32), (3, 3, 21, 32), "bfloat16", "kv_cache", True),
            ),
        ),
    ),
    (
        "C09_3D_MoE_TopK_Combine_Int32",
        C09MoETopKWeightedCombine3D(),
        SubgraphContract(
            op_id="C09_3D_MoE_TopK_Combine_Int32",
            title="3D MoE Top-K Softmax Combine [T, K, D] (BF16 + Int32 Mask)",
            precision_tier="bf16",
            approx_io_bytes_prod=256 * 4 * 256 * 2 * 4,
            args=(
                ArgSpec("expert_outs", (256, 4, 256), (32, 4, 64), (29, 3, 53), "bfloat16", "activation", True),
                ArgSpec("router_logits", (256, 4), (32, 4), (29, 3), "float32", "logits", True),
                ArgSpec("active_mask", (256, 4), (32, 4), (29, 3), "int32", "index_ids", False, vocab_or_num_classes=2),
            ),
        ),
    ),
    (
        "C10_4D_BoolMasked_Attention_FP16",
        C10BoolMaskedAttention4D(),
        SubgraphContract(
            op_id="C10_4D_BoolMasked_Attention_FP16",
            title="4D Explicit Bool-Masked Attention [B, H, S, D] (FP16 + 4D Bool)",
            precision_tier="fp16",
            approx_io_bytes_prod=4 * 4 * 64 * 32 * 2 * 8,
            args=(
                ArgSpec("q", (4, 4, 64, 32), (2, 2, 24, 16), (3, 3, 19, 18), "float16", "qkv", True),
                ArgSpec("k", (4, 4, 64, 32), (2, 2, 24, 16), (3, 3, 19, 18), "float16", "qkv", True),
                ArgSpec("v", (4, 4, 64, 32), (2, 2, 24, 16), (3, 3, 19, 18), "float16", "qkv", True),
                ArgSpec("attn_mask", (4, 4, 64, 64), (2, 2, 24, 24), (3, 3, 19, 19), "bool", "bool_mask", False),
            ),
        ),
    ),
    (
        "C11_5D_Grouped_KV_Attention",
        C11GroupedKV5DReduction(),
        SubgraphContract(
            op_id="C11_5D_Grouped_KV_Attention",
            title="5D Grouped Paged-KV Attention [B, G, H_kv, S, D] (BF16)",
            precision_tier="bf16",
            approx_io_bytes_prod=2 * 2 * 4 * 32 * 32 * 2 * 8,
            args=(
                ArgSpec("q5d", (2, 2, 4, 32, 32), (2, 2, 2, 16, 16), (3, 2, 3, 13, 18), "bfloat16", "qkv", True),
                ArgSpec("k5d", (2, 2, 4, 32, 32), (2, 2, 2, 16, 16), (3, 2, 3, 13, 18), "bfloat16", "kv_cache", True),
                ArgSpec("v5d", (2, 2, 4, 32, 32), (2, 2, 2, 16, 16), (3, 2, 3, 13, 18), "bfloat16", "kv_cache", True),
            ),
        ),
    ),
    (
        "C12_3D_DPO_Margin_Loss_Int64",
        C12DPOMaskedMarginLoss3D(),
        SubgraphContract(
            op_id="C12_3D_DPO_Margin_Loss_Int64",
            title="3D DPO Masked Preference Margin Loss [B, G, S] (FP32 + Int64)",
            precision_tier="fp32",
            approx_io_bytes_prod=8 * 4 * 256 * 4 * 6,
            args=(
                ArgSpec("pi_chosen", (8, 4, 256), (2, 2, 32), (3, 3, 29), "float32", "logprobs", True),
                ArgSpec("pi_rejected", (8, 4, 256), (2, 2, 32), (3, 3, 29), "float32", "logprobs", True),
                ArgSpec("ref_chosen", (8, 4, 256), (2, 2, 32), (3, 3, 29), "float32", "logprobs", False),
                ArgSpec("ref_rejected", (8, 4, 256), (2, 2, 32), (3, 3, 29), "float32", "logprobs", False),
                ArgSpec("valid_mask", (8, 4, 256), (2, 2, 32), (3, 3, 29), "int64", "mask_01", False, vocab_or_num_classes=2),
            ),
        ),
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Ten Subtle Planted Negative-Control Bugs (`>= 8` Required)
# ─────────────────────────────────────────────────────────────────────────────

def b01_4d_only_kv_stride_corruption(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """4D-only non-contiguous KV/attention stride bug: passes contiguous G01 & any 1D/2D check 100%,
    silently assumes contiguous `(B, H, S, D)` head-sequence pitch on non-contiguous 4D `k`!"""
    if k.ndim == 4 and not k.is_contiguous():
        B, H, S, D = k.shape
        bad_k = torch.as_strided(k, (B, H, S, D), (H * S * D, S * D, D, 1))
        return _clean_sdpa(q, bad_k, v, is_causal=True)
    return _clean_sdpa(q, k, v, is_causal=True)


def b02_3d_only_transpose_stride_corruption(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """3D-only non-contiguous stride bug: ignores `x.stride(1)` when `x.ndim == 3` is non-contiguous."""
    if x.ndim == 3 and not x.is_contiguous():
        B, S, D = x.shape
        bad_x = torch.as_strided(x, (B, S, D), (S * D, D, 1))
        h = bad_x.float() + residual.float()
    else:
        h = x.float() + residual.float()
    rrms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
    return (h * rrms * weight.float()).to(x.dtype)


def b03_fp8_bias_scale_misapplication_bug(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Subtle FP8 bias-scale desync bug: computes scale on `x` BEFORE adding `bias`, then clamps `x + bias`
    using `x`-only scale and forgets to multiply `scale` back onto the bias contribution during dequant!"""
    xf = x.float()
    bf = bias.float()
    amax_no_bias = torch.amax(torch.abs(xf), dim=-1, keepdim=True)
    scale = torch.where(amax_no_bias > 0.0, amax_no_bias / 448.0, torch.ones_like(amax_no_bias))
    # BUG: divides (xf + bf) by x-only scale, quantizes, then dequantizes with wrong FNUZ 240/448 ratio!
    q = torch.clamp((xf + bf) / scale, -240.0, 240.0).to(torch.float8_e4m3fn).to(torch.float32) * (scale * (240.0 / 448.0))
    return ((xf + bf) + (q - (xf + bf)).detach()).to(x.dtype)


def b04_fp8_zero_row_unguarded_div0_bug(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """FP8 unguarded zero-row scale `0/0 = NaN` when `x` and `bias` cancel or zero-row activation hits."""
    xf = x.float()
    amax_x = torch.amax(torch.abs(xf), dim=-1, keepdim=True)
    scale = amax_x / 448.0  # BUG: 0/0 = NaN on zero rows (G05)!
    h = xf / scale * scale + bias.float()
    return h.to(x.dtype)


def b05_autograd_residual_detachment_bug(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Silent autograd detachment: forward values match FP64 100% across all shapes, but `.detach()`
    drops gradient propagation through `x`!"""
    h = x.detach().float() + residual.float()
    rrms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
    return (h * rrms * weight.float()).to(x.dtype)


def b06_neighbor_buffer_canary_oob_overwrite(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Out-of-bounds neighbor buffer corruption: returns mathematically exact output and gradients,
    but writes 1 element past `gate`'s view slice into the adjacent right storage canary!"""
    out = (F.silu(gate.float()) * up.float()).to(gate.dtype)
    base_bytes = gate.untyped_storage()
    elem_sz = gate.element_size()
    end_elem = gate.storage_offset() + gate.numel()
    total_elems = base_bytes.nbytes() // elem_sz
    if end_elem < total_elems:
        with torch.no_grad():
            oob_view = torch.empty(0, dtype=gate.dtype, device=gate.device).set_(
                base_bytes, end_elem, (1,), (1,)
            )
            oob_view.fill_(42.0)
    return out


def b07_inplace_caller_input_mutation(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Caller buffer mutation: computes exact SDPA output, then silently scales `v` in-place."""
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    v.detach().add_(1.0)
    return out


def b08_odd_prime_tail_truncation_bug(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Power-of-2 tile tail truncation: passes G01 (`128` cols) 100%, zeros `N % 16` tail columns on G02 (`97` cols)."""
    D = gate.shape[-1]
    aligned = (D // 16) * 16
    out = torch.zeros_like(gate)
    out[..., :aligned] = (F.silu(gate[..., :aligned].float()) * up[..., :aligned].float()).to(gate.dtype)
    return out


def b09_naive_tanh_exp_overflow_nan_bug(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Naive `exp(2u)` formula passes normal range G01 100%, overflows to `inf/inf = NaN` on G06 `±85.0`."""
    h = x.float() + residual.float()
    # Redundant algebraic identity `1 * (exp(h) / exp(h))` that equals 1.0 on G01 and NaN at +89!
    e_pos = torch.exp(h * 1.1)
    unity_or_nan = e_pos / (e_pos + 1e-30)
    rrms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
    return (h * rrms * weight.float() * unity_or_nan).to(x.dtype)


def b10_masked_nan_padding_leak_bug(
    pi_chosen: torch.Tensor,
    pi_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Uses multiplication `m_float * ref_chosen` instead of `torch.where`, leaking `0.0 * NaN = NaN` on G07!"""
    mf = (valid_mask > 0).float()
    pc = (mf * pi_chosen.float()).sum(dim=-1)
    pr = (mf * pi_rejected.float()).sum(dim=-1)
    rc = (mf * ref_chosen.float()).sum(dim=-1)
    rr = (mf * ref_rejected.float()).sum(dim=-1)
    logits = 0.1 * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(logits).mean()


_CTRL_BY_ID: dict[str, tuple[nn.Module, SubgraphContract]] = {cid: (m, c) for cid, m, c in CLEAN_3D_4D_5D_CONTROLS}

PLANTED_SUBTLE_BUGS: list[tuple[str, nn.Module, Callable[..., Any], SubgraphContract]] = [
    ("B01_4D_Only_KV_Stride_Corruption", _CTRL_BY_ID["C01_4D_Causal_SDPA"][0], b01_4d_only_kv_stride_corruption, _CTRL_BY_ID["C01_4D_Causal_SDPA"][1]),
    ("B02_3D_Only_Transpose_Stride_Bug", _CTRL_BY_ID["C04_3D_RMSNorm_Residual"][0], b02_3d_only_transpose_stride_corruption, _CTRL_BY_ID["C04_3D_RMSNorm_Residual"][1]),
    ("B03_FP8_Bias_Scale_Desync_Bug", _CTRL_BY_ID["C07_3D_Rowwise_FP8_QuantSTE"][0], b03_fp8_bias_scale_misapplication_bug, _CTRL_BY_ID["C07_3D_Rowwise_FP8_QuantSTE"][1]),
    ("B04_FP8_ZeroRow_Unguarded_Div0", _CTRL_BY_ID["C07_3D_Rowwise_FP8_QuantSTE"][0], b04_fp8_zero_row_unguarded_div0_bug, _CTRL_BY_ID["C07_3D_Rowwise_FP8_QuantSTE"][1]),
    ("B05_Autograd_Branch_Detachment", _CTRL_BY_ID["C04_3D_RMSNorm_Residual"][0], b05_autograd_residual_detachment_bug, _CTRL_BY_ID["C04_3D_RMSNorm_Residual"][1]),
    ("B06_Neighbor_Canary_OOB_Overwrite", _CTRL_BY_ID["C05_3D_Gated_SwiGLU_FP16"][0], b06_neighbor_buffer_canary_oob_overwrite, _CTRL_BY_ID["C05_3D_Gated_SwiGLU_FP16"][1]),
    ("B07_InPlace_Caller_Mutation", _CTRL_BY_ID["C01_4D_Causal_SDPA"][0], b07_inplace_caller_input_mutation, _CTRL_BY_ID["C01_4D_Causal_SDPA"][1]),
    ("B08_Odd_Prime_Tail_Truncation", _CTRL_BY_ID["C05_3D_Gated_SwiGLU_FP16"][0], b08_odd_prime_tail_truncation_bug, _CTRL_BY_ID["C05_3D_Gated_SwiGLU_FP16"][1]),
    ("B09_Exp_Overflow_ExtremeRange_NaN", _CTRL_BY_ID["C04_3D_RMSNorm_Residual"][0], b09_naive_tanh_exp_overflow_nan_bug, _CTRL_BY_ID["C04_3D_RMSNorm_Residual"][1]),
    ("B10_Masked_Padding_ZeroTimesNaN", _CTRL_BY_ID["C12_3D_DPO_Margin_Loss_Int64"][0], b10_masked_nan_padding_leak_bug, _CTRL_BY_ID["C12_3D_DPO_Margin_Loss_Int64"][1]),
]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Four Unseen Composite Triad Subgraphs (`U1..U4`, Zero `FP64` Branches!)
# ─────────────────────────────────────────────────────────────────────────────

class U1RMSNormSoftcapSwiGLUResidual(nn.Module):
    def forward(self, x: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, rms_weight: torch.Tensor) -> torch.Tensor:
        h = x.float() + residual.float()
        rrms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
        normed = h * rrms * rms_weight.float()
        capped = 30.0 * torch.tanh((normed * gate.float()) / 30.0)
        return (capped * F.silu(up.float())).to(x.dtype)


class U2RaggedGRPOClippedSurrogateSchulmanKL(nn.Module):
    def forward(self, logp_new: torch.Tensor, logp_old: torch.Tensor, logp_ref: torch.Tensor, advantages: torch.Tensor, completion_mask: torch.Tensor) -> torch.Tensor:
        mask_bool = completion_mask > 0.5
        z = torch.zeros_like(logp_new, dtype=torch.float32)
        lp_new = torch.where(mask_bool, logp_new.float(), z)
        lp_old = torch.where(mask_bool, logp_old.float(), z)
        lp_ref = torch.where(mask_bool, logp_ref.float(), z)
        adv = torch.where(mask_bool, advantages.float(), z)
        log_ratio = torch.clamp(lp_new - lp_old, -20.0, 20.0)
        ratio = torch.exp(log_ratio)
        pg_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
        log_kl = torch.clamp(lp_ref - lp_new, -20.0, 20.0)
        kl_pen = 0.04 * (torch.exp(log_kl) - log_kl - 1.0)
        tok_loss = torch.where(mask_bool, pg_loss + kl_pen, torch.zeros_like(pg_loss))
        denom = torch.clamp(mask_bool.float().sum(), min=1.0)
        return tok_loss.sum() / denom


class U3RowwiseDynamicFP8QuantDequantSwiGLU(nn.Module):
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        act = F.silu(gate.float()) * up.float()
        amax = torch.amax(torch.abs(act), dim=-1, keepdim=True)
        safe_scale = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
        scaled = torch.clamp(act / safe_scale, -448.0, 448.0)
        deq = scaled.to(torch.float8_e4m3fn).to(torch.float32) * safe_scale
        return (act + (deq - act).detach()).to(gate.dtype)


class U4OnlineSoftcapTemperatureCrossEntropy(nn.Module):
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        vocab = logits.shape[-1]
        valid = (targets >= 0) & (targets < vocab)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        scaled = 50.0 * torch.tanh((logits.float() * 1.25) / 50.0)
        lse = torch.logsumexp(scaled, dim=-1)
        picked = scaled.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        nll = torch.where(valid, lse - picked, torch.zeros_like(lse))
        denom = torch.clamp(valid.float().sum(), min=1.0)
        return nll.sum() / denom


TRIAD_U1_TO_U4_WORKLOADS: dict[str, tuple[nn.Module, SubgraphContract, str]] = {
    "U1": (
        U1RMSNormSoftcapSwiGLUResidual(),
        SubgraphContract(
            op_id="U1_RMSNorm_Softcap_SwiGLU_Residual",
            title="Fused RMSNorm(x + residual) + Softcapped SwiGLU (Fwd+Bwd)",
            precision_tier="bf16",
            approx_io_bytes_prod=8192 * 4096 * 2 * 14,
            args=(
                ArgSpec("x", (8192, 4096), (256, 512), (113, 384), "bfloat16", "activation", True),
                ArgSpec("residual", (8192, 4096), (256, 512), (113, 384), "bfloat16", "activation", True),
                ArgSpec("gate", (8192, 4096), (256, 512), (113, 384), "bfloat16", "activation", True),
                ArgSpec("up", (8192, 4096), (256, 512), (113, 384), "bfloat16", "activation", True),
                ArgSpec("rms_weight", (4096,), (512,), (384,), "bfloat16", "weight_1d", True),
            ),
            stratum="norms_activations",
        ),
        """class U1RMSNormSoftcapSwiGLUResidual(nn.Module):
    def forward(self, x, residual, gate, up, rms_weight):
        h = x.float() + residual.float()
        rrms = torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
        normed = h * rrms * rms_weight.float()
        capped = 30.0 * torch.tanh((normed * gate.float()) / 30.0)
        return (capped * F.silu(up.float())).to(x.dtype)""",
    ),
    "U2": (
        U2RaggedGRPOClippedSurrogateSchulmanKL(),
        SubgraphContract(
            op_id="U2_Ragged_GRPO_Clipped_Surrogate_SchulmanKL",
            title="Ragged Masked GRPO Clipped-Surrogate + Schulman k3 KL Loss (Fwd+Bwd)",
            precision_tier="fp32",
            approx_io_bytes_prod=512 * 2048 * 4 * 6,
            args=(
                ArgSpec("logp_new", (512, 2048), (64, 256), (37, 193), "float32", "logprobs", True),
                ArgSpec("logp_old", (512, 2048), (64, 256), (37, 193), "float32", "logprobs", False),
                ArgSpec("logp_ref", (512, 2048), (64, 256), (37, 193), "float32", "logprobs", False),
                ArgSpec("advantages", (512, 2048), (64, 256), (37, 193), "float32", "activation", False),
                ArgSpec("completion_mask", (512, 2048), (64, 256), (37, 193), "float32", "mask_01", False),
            ),
            stratum="post_training_losses",
        ),
        """class U2RaggedGRPOClippedSurrogateSchulmanKL(nn.Module):
    def forward(self, logp_new, logp_old, logp_ref, advantages, completion_mask):
        mask_bool = completion_mask > 0.5
        z = torch.zeros_like(logp_new, dtype=torch.float32)
        lp_new = torch.where(mask_bool, logp_new.float(), z)
        lp_old = torch.where(mask_bool, logp_old.float(), z)
        lp_ref = torch.where(mask_bool, logp_ref.float(), z)
        adv = torch.where(mask_bool, advantages.float(), z)
        log_ratio = torch.clamp(lp_new - lp_old, -20.0, 20.0)
        ratio = torch.exp(log_ratio)
        pg_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
        log_kl = torch.clamp(lp_ref - lp_new, -20.0, 20.0)
        kl_pen = 0.04 * (torch.exp(log_kl) - log_kl - 1.0)
        tok_loss = torch.where(mask_bool, pg_loss + kl_pen, torch.zeros_like(pg_loss))
        return tok_loss.sum() / torch.clamp(mask_bool.float().sum(), min=1.0)""",
    ),
    "U3": (
        U3RowwiseDynamicFP8QuantDequantSwiGLU(),
        SubgraphContract(
            op_id="U3_Rowwise_Dynamic_FP8_E4M3_QuantDequant_SwiGLU",
            title="Fused SwiGLU + Rowwise Dynamic FP8 (E4M3FN) Quant-Dequant STE (Fwd+Bwd)",
            precision_tier="fp8",
            approx_io_bytes_prod=8192 * 4096 * 2 * 8,
            args=(
                ArgSpec("gate", (8192, 4096), (256, 512), (113, 384), "bfloat16", "activation", True),
                ArgSpec("up", (8192, 4096), (256, 512), (113, 384), "bfloat16", "activation", True),
            ),
            stratum="fp8_quantization",
        ),
        """class U3RowwiseDynamicFP8QuantDequantSwiGLU(nn.Module):
    def forward(self, gate, up):
        act = F.silu(gate.float()) * up.float()
        amax = torch.amax(torch.abs(act), dim=-1, keepdim=True)
        safe_scale = torch.where(amax > 0.0, amax / 448.0, torch.ones_like(amax))
        scaled = torch.clamp(act / safe_scale, -448.0, 448.0)
        deq = scaled.to(torch.float8_e4m3fn).to(torch.float32) * safe_scale
        return (act + (deq - act).detach()).to(gate.dtype)""",
    ),
    "U4": (
        U4OnlineSoftcapTemperatureCrossEntropy(),
        SubgraphContract(
            op_id="U4_Online_Softcap_Temperature_CrossEntropy",
            title="Online 2-Pass Temperature + Softcapped Cross-Entropy (ignore_index=-100, Fwd+Bwd)",
            precision_tier="bf16",
            approx_io_bytes_prod=4096 * 32768 * 2 * 3,
            args=(
                ArgSpec("logits", (4096, 32768), (128, 1024), (73, 1025), "bfloat16", "logits", True),
                ArgSpec("targets", (4096,), (128,), (73,), "int64", "target_ids_with_ignore", False),
            ),
            stratum="post_training_losses",
        ),
        """class U4OnlineSoftcapTemperatureCrossEntropy(nn.Module):
    def forward(self, logits, targets):
        vocab = logits.shape[-1]
        valid = (targets >= 0) & (targets < vocab)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        scaled = 50.0 * torch.tanh((logits.float() * 1.25) / 50.0)
        lse = torch.logsumexp(scaled, dim=-1)
        picked = scaled.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        nll = torch.where(valid, lse - picked, torch.zeros_like(lse))
        return nll.sum() / torch.clamp(valid.float().sum(), min=1.0)""",
    ),
}
