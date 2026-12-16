"""Numerically Stable Reduction Primitives & Closed-Core Runtime Dispatch (`cruxia.primitives`).

In the Apache-2.0 qualifier (`cruxia`), these operators provide numerically stable `FP32`-upcast
reference reductions across `Softmax`, `LogSumExp`, `Softcap Cross-Entropy`, and `RMSNorm` for
12-gate differential qualification and local FX compilation.

When the closed-core `cruxia-runtime` binary (`CRUXIA-BINARY-RUNTIME-1.0`) is installed in an
Enterprise VPC, hardware-specialized multi-pass GPU kernels are dispatched automatically via
`cruxia_runtime.primitives`.
"""
from __future__ import annotations

import torch

try:
    import cruxia_runtime.primitives as _rt_primitives  # type: ignore[import-not-found]

    HAS_CRUXIA_RUNTIME = True
except Exception:
    _rt_primitives = None
    HAS_CRUXIA_RUNTIME = False

PRIMITIVE_BANK_PROMPT_GUIDANCE: str = ""


def online_softcap_cross_entropy_2pass(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    temp_scale: float = 1.25,
    softcap: float = 50.0,
    silicon_id: str = "",
) -> torch.Tensor:
    """Numerically stable Softcapped Temperature Cross-Entropy (`ignore_index=-100`, `Fwd+Bwd`)."""
    if HAS_CRUXIA_RUNTIME and logits.is_cuda:
        return _rt_primitives.online_softcap_cross_entropy_2pass(
            logits,
            targets,
            temp_scale=temp_scale,
            softcap=softcap,
            silicon_id=silicon_id,
        )
    vocab = logits.shape[-1]
    valid = (targets >= 0) & (targets < vocab)
    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    scaled = logits.float() * temp_scale
    if softcap > 0.0:
        scaled = softcap * torch.tanh(scaled / softcap)
    lse = torch.logsumexp(scaled, dim=-1)
    picked = scaled.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(valid, lse - picked, torch.zeros_like(lse))
    return nll.sum() / torch.clamp(valid.float().sum(), min=1.0)


def online_logsumexp_2pass(x: torch.Tensor, *, silicon_id: str = "") -> torch.Tensor:
    """Numerically stable `FP32+`-accumulated `LogSumExp` over the trailing dimension."""
    if HAS_CRUXIA_RUNTIME and isinstance(x, torch.Tensor) and x.is_cuda:
        return _rt_primitives.online_logsumexp_2pass(x, silicon_id=silicon_id)
    acc = x if (isinstance(x, torch.Tensor) and x.dtype == torch.float64) else x.float()
    return torch.logsumexp(acc, dim=-1).to(x.dtype)


def online_softmax_2pass(x: torch.Tensor, *, silicon_id: str = "") -> torch.Tensor:
    """Numerically stable `FP32+`-accumulated `Softmax` over the trailing dimension."""
    if HAS_CRUXIA_RUNTIME and isinstance(x, torch.Tensor) and x.is_cuda:
        return _rt_primitives.online_softmax_2pass(x, silicon_id=silicon_id)
    acc = x if (isinstance(x, torch.Tensor) and x.dtype == torch.float64) else x.float()
    return torch.softmax(acc, dim=-1).to(x.dtype)


def tiled_rmsnorm_2pass(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    silicon_id: str = "",
) -> torch.Tensor:
    """Numerically stable `FP32`-accumulated `RMSNorm` over the trailing dimension."""
    if HAS_CRUXIA_RUNTIME and x.is_cuda:
        return _rt_primitives.tiled_rmsnorm_2pass(x, weight, eps=eps, silicon_id=silicon_id)
    xf = x.float()
    rrms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return (xf * rrms * weight.float()).to(x.dtype)


def format_u4_standalone_kernel_source(
    temp_scale: float = 1.25,
    softcap: float = 50.0,
    silicon_id: str = "nvidia_sm90_hopper",
) -> str:
    """Fail closed in the Apache-2.0 qualifier; Triton synthesis codegen ships in `cruxia-runtime`."""
    if HAS_CRUXIA_RUNTIME:
        return _rt_primitives.format_u4_standalone_kernel_source(
            temp_scale=temp_scale,
            softcap=softcap,
            silicon_id=silicon_id,
        )
    raise RuntimeError(
        "[CRUXIA RUNTIME REQUIRED] Closed-core multi-pass Triton kernel synthesis codegen requires "
        "`cruxia-runtime` (`CRUXIA-BINARY-RUNTIME-1.0`, https://cruxia.ai/ · mars@cruxia.ai)."
    )
