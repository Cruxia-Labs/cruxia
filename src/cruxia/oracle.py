"""Zero-Handwritten-Probe Differential Oracle (`cruxia.oracle`).

Features:
  1. Automatic `TorchDispatchMode` + `torch.func.functional_call` IEEE-754 `FP64` (`binary64`)
     reference lifting — ZERO handwritten `if x.dtype == torch.float64` branches required in user code.
  2. Pluggable Reference Execution Backends:
       - `OnDeviceFP64ReferenceBackend` (default on FP64-capable CUDA/ROCm GPUs)
       - `HostCPUExactFP64Bridge` (executes exact `FP64` reference & Jacobian on Host CPU against
         live accelerator candidate outputs; mandatory for systolic ASICs like AWS Trainium).
  3. True `1D / 2D / 3D / 4D / 5D+` non-contiguous transposed/sliced/strided view generators
     (`G03` input views + `G09` upstream `grad_output` views + exact stride-preserving cloning).
  4. Byte-exact `uint8` caller-immutability & 128-element left/right storage-canary out-of-bounds
     neighbor write detectors (`G04`), autograd-detachment checks, and fail-closed dtype/timeout gates
     (`UNSUPPORTED_DTYPE` and `INCONCLUSIVE_TIMEOUT`, never false-clean).
  5. Per-silicon precision contract lookup (`nvidia_e4m3fn`, `amd_e4m3fnuz`, `trainium_cfp8`) and
     hardware-calibrated Cold-L2 cache-flushed Forward+Backward benchmarking.
"""
from __future__ import annotations

import base64
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from .firewall import scrub_secrets
from .precision import (
    SILICON_CONTRACTS,
    SiliconPrecisionContract,
    get_silicon_contract,
    is_target_silicon_physically_present,
)

# Explicitly supported runtime dtypes; anything outside this set fails closed (`UNSUPPORTED_DTYPE`).
SUPPORTED_TORCH_DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float64": torch.float64,
    "fp64": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}
if hasattr(torch, "float8_e4m3fn"):
    SUPPORTED_TORCH_DTYPES["float8_e4m3fn"] = torch.float8_e4m3fn
    SUPPORTED_TORCH_DTYPES["fp8"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e4m3fnuz"):
    SUPPORTED_TORCH_DTYPES["float8_e4m3fnuz"] = torch.float8_e4m3fnuz
if hasattr(torch, "float8_e5m2"):
    SUPPORTED_TORCH_DTYPES["float8_e5m2"] = torch.float8_e5m2

ALLOWED_DTYPE_SET: frozenset[torch.dtype] = frozenset(SUPPORTED_TORCH_DTYPES.values())
_LOW_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset({torch.float16, torch.bfloat16, torch.float32})
_FP8_DTYPES: frozenset[torch.dtype] = frozenset(
    getattr(torch, attr)
    for attr in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
    if hasattr(torch, attr)
)


@dataclass(frozen=True)
class ArgSpec:
    name: str
    prod_shape: tuple[int, ...]
    test_shape: tuple[int, ...]
    odd_shape: tuple[int, ...]
    dtype: str
    kind: str = "activation"
    requires_grad: bool = False
    vocab_or_num_classes: int = 128

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prod_shape"] = list(self.prod_shape)
        d["test_shape"] = list(self.test_shape)
        d["odd_shape"] = list(self.odd_shape)
        return d


@dataclass(frozen=True)
class SubgraphContract:
    op_id: str
    title: str
    precision_tier: str  # "bf16" | "fp16" | "fp32" | "fp8"
    approx_io_bytes_prod: int
    args: tuple[ArgSpec, ...]
    stratum: str = "general"
    forward_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "title": self.title,
            "precision_tier": self.precision_tier,
            "approx_io_bytes_prod": self.approx_io_bytes_prod,
            "stratum": self.stratum,
            "forward_only": self.forward_only,
            "args": [a.to_dict() for a in self.args],
        }


def resolve_supported_dtype(dt: str | torch.dtype) -> Optional[torch.dtype]:
    if isinstance(dt, torch.dtype):
        return dt if dt in ALLOWED_DTYPE_SET else None
    key = str(dt).replace("torch.", "").strip().lower()
    return SUPPORTED_TORCH_DTYPES.get(key)


class FP64ReferenceDispatchMode(TorchDispatchMode):
    """Automatic ATen dispatch-level `FP64` reference lifter (zero user `FP64` branches needed).

    Promotes `fp16`/`bf16`/`fp32` intermediates, `.float()`/`.to(dtype)` casts, and tensor factory
    calls to IEEE-754 `torch.float64`, while preserving explicit `float8_*` quantization rounding
    steps and all integer/boolean indexing semantics.
    """

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Optional[dict[str, Any]] = None) -> Any:
        kw = dict(kwargs or {})
        is_to_op = func in (
            torch.ops.aten._to_copy.default,
            torch.ops.aten.to.dtype,
            torch.ops.aten.to.dtype_layout,
            torch.ops.aten.to.device,
        )
        target_dt = kw.get("dtype", None)
        if is_to_op and len(args) >= 2 and isinstance(args[1], torch.dtype):
            target_dt = args[1]

        # Preserve explicit low-bit FP8 quantization step accurately via FP32 -> FP8 rounding
        if is_to_op and target_dt in _FP8_DTYPES:
            src = args[0]
            if isinstance(src, torch.Tensor) and src.dtype == torch.float64:
                src = src.to(torch.float32)
            return func(src, *args[1:], **kw)

        def _lift(val: Any) -> Any:
            if isinstance(val, torch.Tensor) and val.dtype in _LOW_FLOAT_DTYPES:
                return val.to(torch.float64)
            if isinstance(val, list):
                return [_lift(x) for x in val]
            if isinstance(val, tuple):
                return tuple(_lift(x) for x in val)
            return val

        lifted_args = tuple(_lift(a) for a in args)
        if is_to_op and len(lifted_args) >= 2 and lifted_args[1] in _LOW_FLOAT_DTYPES:
            lifted_args = (lifted_args[0], torch.float64) + lifted_args[2:]
        if kw.get("dtype") in _LOW_FLOAT_DTYPES:
            kw["dtype"] = torch.float64
        lifted_kw = {k: _lift(v) for k, v in kw.items()}
        return func(*lifted_args, **lifted_kw)


def _math_sdpa_context() -> Any:
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        return torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
    return nullcontext()


def execute_automatic_fp64_reference(
    ref_fn_or_module: Callable[..., Any],
    raw_inputs: Sequence[torch.Tensor],
    requires_grad_flags: Sequence[bool],
    *,
    exec_device: str | torch.device,
    upstream_grad_raw: Optional[torch.Tensor] = None,
    compute_backward: bool = True,
) -> tuple[torch.Tensor, list[Optional[torch.Tensor]]]:
    """Execute `ref_fn_or_module` in lifted IEEE-754 `FP64` on `exec_device` without mutating module state."""
    in64: list[torch.Tensor] = []
    for t, req_g in zip(raw_inputs, requires_grad_flags):
        if t.dtype in _FP8_DTYPES:
            c = t.detach().contiguous().to(device=exec_device, dtype=torch.float32).to(torch.float64).clone()
        elif t.is_floating_point():
            c = t.detach().contiguous().to(device=exec_device, dtype=torch.float64).clone()
        else:
            c = t.detach().contiguous().to(device=exec_device).clone()
        c.requires_grad_(bool(req_g and c.is_floating_point()))
        in64.append(c)

    with ExitStack() as stack:
        stack.enter_context(_math_sdpa_context())
        if isinstance(ref_fn_or_module, nn.Module):
            lifted_state: dict[str, torch.Tensor] = {}
            for name, p in ref_fn_or_module.named_parameters():
                if p.dtype in _FP8_DTYPES:
                    lp = p.detach().to(device=exec_device, dtype=torch.float32).to(torch.float64)
                elif p.is_floating_point():
                    lp = p.detach().to(device=exec_device, dtype=torch.float64)
                else:
                    lp = p.detach().to(device=exec_device)
                lifted_state[name] = lp
            for name, b in ref_fn_or_module.named_buffers():
                if b.dtype in _FP8_DTYPES:
                    lb = b.detach().to(device=exec_device, dtype=torch.float32).to(torch.float64)
                elif b.is_floating_point():
                    lb = b.detach().to(device=exec_device, dtype=torch.float64)
                else:
                    lb = b.detach().to(device=exec_device)
                lifted_state[name] = lb
            stack.enter_context(FP64ReferenceDispatchMode())
            out64 = torch.func.functional_call(ref_fn_or_module, lifted_state, tuple(in64))
        else:
            stack.enter_context(FP64ReferenceDispatchMode())
            out64 = ref_fn_or_module(*in64)

        if isinstance(out64, (tuple, list)):
            out64 = out64[0]
        if out64.dtype in _FP8_DTYPES:
            out64 = out64.to(torch.float32).to(torch.float64)
        elif out64.is_floating_point() and out64.dtype != torch.float64:
            out64 = out64.to(torch.float64)

        grads64: list[Optional[torch.Tensor]] = [None] * len(in64)
        req_idx = [i for i, flg in enumerate(requires_grad_flags) if flg and in64[i].is_floating_point()]
        if compute_backward and req_idx and out64.is_floating_point() and out64.requires_grad:
            assert upstream_grad_raw is not None
            up64 = upstream_grad_raw.detach().to(device=exec_device, dtype=torch.float64)
            req_tensors = [in64[i] for i in req_idx]
            g_tuple = torch.autograd.grad((out64 * up64).sum(), req_tensors, allow_unused=True)
            for idx, gt in zip(req_idx, g_tuple):
                grads64[idx] = torch.zeros_like(in64[idx]) if gt is None else gt.detach()

    return out64.detach(), grads64


class ReferenceBackend:
    """Pluggable reference execution strategy for `CruxiaDifferentialOracle`."""

    provenance_tag: str = "On-Device Exact FP64 Reference"

    def run_reference(
        self,
        ref_fn_or_module: Callable[..., Any],
        raw_inputs: Sequence[torch.Tensor],
        requires_grad_flags: Sequence[bool],
        *,
        candidate_device: str | torch.device,
        upstream_grad_raw: Optional[torch.Tensor],
        compute_backward: bool,
    ) -> tuple[torch.Tensor, list[Optional[torch.Tensor]], str]:
        raise NotImplementedError


class OnDeviceFP64ReferenceBackend(ReferenceBackend):
    provenance_tag: str = "On-Device Exact FP64 Reference"

    def run_reference(
        self,
        ref_fn_or_module: Callable[..., Any],
        raw_inputs: Sequence[torch.Tensor],
        requires_grad_flags: Sequence[bool],
        *,
        candidate_device: str | torch.device,
        upstream_grad_raw: Optional[torch.Tensor],
        compute_backward: bool,
    ) -> tuple[torch.Tensor, list[Optional[torch.Tensor]], str]:
        out64, grads64 = execute_automatic_fp64_reference(
            ref_fn_or_module,
            raw_inputs,
            requires_grad_flags,
            exec_device=candidate_device,
            upstream_grad_raw=upstream_grad_raw,
            compute_backward=compute_backward,
        )
        return out64, grads64, self.provenance_tag


class HostCPUExactFP64Bridge(ReferenceBackend):
    """Host-CPU Exact IEEE-754 `FP64` Reference Bridge for ASICs without on-chip `FP64` (e.g., AWS Trainium)."""

    def __init__(self, device_label: str = "Device") -> None:
        self.device_label = device_label
        self.provenance_tag = f"{device_label} Candidate vs. Host-CPU Exact FP64 Reference"

    def run_reference(
        self,
        ref_fn_or_module: Callable[..., Any],
        raw_inputs: Sequence[torch.Tensor],
        requires_grad_flags: Sequence[bool],
        *,
        candidate_device: str | torch.device,
        upstream_grad_raw: Optional[torch.Tensor],
        compute_backward: bool,
    ) -> tuple[torch.Tensor, list[Optional[torch.Tensor]], str]:
        out64_cpu, grads64_cpu = execute_automatic_fp64_reference(
            ref_fn_or_module,
            raw_inputs,
            requires_grad_flags,
            exec_device="cpu",
            upstream_grad_raw=upstream_grad_raw,
            compute_backward=compute_backward,
        )
        out64 = out64_cpu.to(device=candidate_device)
        grads64 = [None if g is None else g.to(device=candidate_device) for g in grads64_cpu]
        return out64, grads64, self.provenance_tag


class LocalHostCPUFP64ReferenceBackend(ReferenceBackend):
    """Exact IEEE-754 `FP64` Reference on the local Host CPU when targeting local Host CPU."""

    provenance_tag: str = "Local Host-CPU Exact FP64 Reference"

    def run_reference(
        self,
        ref_fn_or_module: Callable[..., Any],
        raw_inputs: Sequence[torch.Tensor],
        requires_grad_flags: Sequence[bool],
        *,
        candidate_device: str | torch.device,
        upstream_grad_raw: Optional[torch.Tensor],
        compute_backward: bool,
    ) -> tuple[torch.Tensor, list[Optional[torch.Tensor]], str]:
        out64_cpu, grads64_cpu = execute_automatic_fp64_reference(
            ref_fn_or_module,
            raw_inputs,
            requires_grad_flags,
            exec_device="cpu",
            upstream_grad_raw=upstream_grad_raw,
            compute_backward=compute_backward,
        )
        out64 = out64_cpu.to(device=candidate_device)
        grads64 = [None if g is None else g.to(device=candidate_device) for g in grads64_cpu]
        return out64, grads64, self.provenance_tag


class HostCPUContractSimulationBackend(ReferenceBackend):
    """Honest Host-CPU Exact FP64 Simulation Backend when target accelerator is not physically present."""

    provenance_tag: str = "Host-CPU Exact FP64 Contract Simulation (target accelerator not physically present)"

    def run_reference(
        self,
        ref_fn_or_module: Callable[..., Any],
        raw_inputs: Sequence[torch.Tensor],
        requires_grad_flags: Sequence[bool],
        *,
        candidate_device: str | torch.device,
        upstream_grad_raw: Optional[torch.Tensor],
        compute_backward: bool,
    ) -> tuple[torch.Tensor, list[Optional[torch.Tensor]], str]:
        out64_cpu, grads64_cpu = execute_automatic_fp64_reference(
            ref_fn_or_module,
            raw_inputs,
            requires_grad_flags,
            exec_device="cpu",
            upstream_grad_raw=upstream_grad_raw,
            compute_backward=compute_backward,
        )
        out64 = out64_cpu.to(device=candidate_device)
        grads64 = [None if g is None else g.to(device=candidate_device) for g in grads64_cpu]
        return out64, grads64, self.provenance_tag


# ─────────────────────────────────────────────────────────────────────────────
# Arbitrary 1D / 2D / 3D / 4D / 5D+ Non-Contiguous Strided & Transposed Views
# ─────────────────────────────────────────────────────────────────────────────

def _alloc_filled_like_dtype(shape: Sequence[int], fill_float: float, dtype: torch.dtype, device: str | torch.device) -> torch.Tensor:
    if dtype in _FP8_DTYPES:
        return torch.full(tuple(shape), fill_float, dtype=torch.float32, device=device).to(dtype)
    if dtype == torch.bool:
        return torch.full(tuple(shape), True, dtype=torch.bool, device=device)
    if not dtype.is_floating_point:
        return torch.full(tuple(shape), int(abs(fill_float)) or 1, dtype=dtype, device=device)
    return torch.full(tuple(shape), fill_float, dtype=dtype, device=device)


def make_noncontiguous_strided_view(
    t: torch.Tensor,
    *,
    mode: str = "transposed_outer",
    poison_fill: float = 5.5,
) -> torch.Tensor:
    """Build true `1D / 2D / 3D / 4D / 5D+` non-contiguous strided/transposed views with poison-filled gaps.

    Modes:
      - `"transposed_outer"`:
          * `1D (D0,)`: step-2 slice `[2 : 2 + 2*D0 : 2]` (`stride=(2,)`).
          * `2D (R, C)`: step-2 along both axes `[::2, ::2]` (`stride=(4*C, 2)`).
          * `3D (B, S, D)`: transposed `(2*S, B, 2*D).transpose(0, 1)[:, ::2, :D]` so outer batch/seq axes
            are permuted AND interleaved (`stride(0) < stride(1)`, `stride(-1) == 1`, `is_contiguous() == False`).
          * `4D (B, H, S, D)` (Attention / KV-cache head-transposed layout!):
            allocated as `(B, 2*S, 2*H, D).transpose(1, 2)[:, ::2, ::2, :]` -> logical shape `(B, H, S, D)`
            with non-monotonic permuted head/seq strides (`stride(1) < stride(2)`), poison heads & tokens
            interleaved, and `stride(-1) == 1`.
          * `>=5D (D0, D1, D2, ..., D_{k-1})`: allocated with `2x` interleaved dims on axes 1 & 2,
            `.transpose(1, 2)` + `[..., ::2]` on axes 1 & 2 (`is_contiguous() == False`, `stride(-1) == 1`).
      - `"step2_all_axes"`:
          * Step-2 strided slice `[::2, ::2, ..., ::2]` across EVERY axis including `stride(-1) == 2`.
    """
    shp = tuple(t.shape)
    nd = t.ndim
    if nd == 0 or t.numel() == 0:
        return t.detach().clone()

    if mode == "step2_all_axes" or nd == 1:
        alloc_shape = tuple(d * 2 + 2 for d in shp)
        buf = _alloc_filled_like_dtype(alloc_shape, poison_fill, t.dtype, t.device)
        slices = tuple(slice(1, 1 + d * 2, 2) for d in shp)
        view = buf[slices]
        view.copy_(t.detach())
        return view

    if nd == 2:
        R, C = shp
        buf = _alloc_filled_like_dtype((R * 2, C * 2), poison_fill, t.dtype, t.device)
        view = buf[::2, ::2]
        view.copy_(t.detach())
        return view

    if nd == 3:
        B, S, D = shp
        buf = _alloc_filled_like_dtype((S * 2, B, D * 2), poison_fill, t.dtype, t.device)
        view = buf.transpose(0, 1)[:, ::2, :D]
        view.copy_(t.detach())
        return view

    if nd == 4:
        B, H, S, D = shp
        buf = _alloc_filled_like_dtype((B, S * 2, H * 2, D), poison_fill, t.dtype, t.device)
        view = buf.transpose(1, 2)[:, ::2, ::2, :]
        view.copy_(t.detach())
        return view

    # nd >= 5 (e.g., 5D Paged/Grouped KV [B, G, H_kv, S, D])
    d0, d1, d2 = shp[0], shp[1], shp[2]
    tail = shp[3:]
    tail_padded = tuple(tail[:-1]) + (tail[-1] * 2,)
    buf = _alloc_filled_like_dtype((d0, d2 * 2, d1 * 2) + tail_padded, poison_fill, t.dtype, t.device)
    perm_view = buf.transpose(1, 2)
    idx = (slice(None), slice(0, d1 * 2, 2), slice(0, d2 * 2, 2)) + tuple(slice(0, x) for x in tail)
    view = perm_view[idx]
    view.copy_(t.detach())
    return view


def clone_preserving_exact_strides(
    t: torch.Tensor,
    *,
    requires_grad: bool = False,
    poison_fill: float = 3.25,
) -> torch.Tensor:
    """Clone `t` while preserving its EXACT arbitrary `1D..5D+` non-contiguous strides and poison gaps."""
    if t.is_contiguous() or t.ndim == 0 or t.numel() == 0:
        c = t.detach().clone()
        c.requires_grad_(bool(requires_grad and c.is_floating_point()))
        return c

    strides = tuple(int(s) for s in t.stride())
    shape = tuple(int(d) for d in t.shape)
    if any(s < 0 for s in strides):
        c = t.detach().clone()
        c.requires_grad_(bool(requires_grad and c.is_floating_point()))
        return c

    span = sum((d - 1) * s for d, s in zip(shape, strides) if d > 0) + 1
    pad_offset = 16
    backing = _alloc_filled_like_dtype((span + 2 * pad_offset,), poison_fill, t.dtype, t.device)
    view = torch.as_strided(backing, size=shape, stride=strides, storage_offset=pad_offset)
    view.copy_(t.detach())
    view = view.detach()
    view.requires_grad_(bool(requires_grad and view.is_floating_point()))
    return view


def _raw_bytes_snapshot(t: torch.Tensor) -> torch.Tensor:
    """Dtype-universal bit-exact byte snapshot (`fp16`, `bf16`, `fp32`, `fp64`, `fp8`, `int32`, `int64`, `bool`)."""
    return t.detach().contiguous().view(torch.uint8).clone()


# ─────────────────────────────────────────────────────────────────────────────
# Main 12-Gate Universal Differential Oracle
# ─────────────────────────────────────────────────────────────────────────────

class CruxiaDifferentialOracle:
    """Operator-agnostic 12-Gate `FP64` + `1D..5D` Stride + Canary + Autograd-Detachment Verifier."""

    def __init__(
        self,
        device: str = "cuda",
        *,
        silicon_target: Optional[str] = None,
        reference_backend: Optional[ReferenceBackend] = None,
    ) -> None:
        self.device = device
        dev_low = str(device).lower()
        if dev_low.startswith("cuda") and torch.cuda.is_available():
            exec_dev = f"cuda:{torch.cuda.get_device_name(0).strip()}"
        elif dev_low.startswith("mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            exec_dev = "apple_mps"
        else:
            mach = (platform.machine() or "generic").strip().lower()
            exec_dev = f"host_cpu_{mach}"

        self.executed_device = exec_dev
        self.silicon: SiliconPrecisionContract = (
            get_silicon_contract(silicon_target) if silicon_target else get_silicon_contract(exec_dev)
        )
        self.live_target_hardware_verified: bool = is_target_silicon_physically_present(self.silicon, exec_dev)
        if reference_backend is not None:
            self.ref_backend = reference_backend
        elif not self.live_target_hardware_verified:
            self.ref_backend = HostCPUContractSimulationBackend()
        elif exec_dev.startswith("host_cpu_"):
            self.ref_backend = LocalHostCPUFP64ReferenceBackend()
        elif self.silicon.requires_host_cpu_fp64_bridge:
            self.ref_backend = HostCPUExactFP64Bridge(device_label=self.silicon.display_name)
        else:
            self.ref_backend = OnDeviceFP64ReferenceBackend()

    def _validate_contract_dtypes(self, contract: SubgraphContract, runtime_tensors: Optional[Sequence[torch.Tensor]] = None) -> Optional[str]:
        for a in contract.args:
            if resolve_supported_dtype(a.dtype) is None:
                return f"UNSUPPORTED_DTYPE on `{a.name}`: {a.dtype!r}"
        if runtime_tensors is not None:
            for idx, t in enumerate(runtime_tensors):
                if isinstance(t, torch.Tensor) and t.dtype not in ALLOWED_DTYPE_SET:
                    nm = contract.args[idx].name if idx < len(contract.args) else f"arg_{idx}"
                    return f"UNSUPPORTED_DTYPE on `{nm}`: {t.dtype}"
        return None

    def make_inputs(
        self,
        contract: SubgraphContract,
        shape_attr: str,
        seed: int,
    ) -> list[torch.Tensor]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        tensors: list[torch.Tensor] = []
        vocab_hint = 128
        for a in contract.args:
            if a.kind == "logits":
                vocab_hint = getattr(a, shape_attr)[-1]
            elif a.vocab_or_num_classes > 0 and a.kind in ("target_ids_with_ignore", "index_ids", "expert_ids"):
                vocab_hint = a.vocab_or_num_classes

        for a in contract.args:
            shp = tuple(getattr(a, shape_attr))
            dt = resolve_supported_dtype(a.dtype)
            if dt is None:
                raise TypeError(f"UNSUPPORTED_DTYPE: {a.dtype}")

            if a.kind in ("activation", "logits", "qkv", "kv_cache"):
                base = torch.randn(shp, generator=g, dtype=torch.float32) * 0.95
                t = base.to(device=self.device, dtype=dt)
            elif a.kind == "matrix_weight":
                fan_in = max(1, shp[-1]) if len(shp) >= 1 else 1
                base = torch.randn(shp, generator=g, dtype=torch.float32) * (1.0 / (fan_in ** 0.5))
                t = base.to(device=self.device, dtype=dt)
            elif a.kind in ("weight_1d", "weight", "rmsnorm_weight", "scale"):
                base = 0.75 + 0.30 * torch.randn(shp, generator=g, dtype=torch.float32)
                t = base.to(device=self.device, dtype=dt)
            elif a.kind == "positive_scale":
                base = torch.rand(shp, generator=g, dtype=torch.float32) * 0.5 + 0.25
                t = base.to(device=self.device, dtype=dt)
            elif a.kind == "bias":
                base = 0.15 * torch.randn(shp, generator=g, dtype=torch.float32)
                t = base.to(device=self.device, dtype=dt)
            elif a.kind == "logprobs":
                base = -2.4 + 1.15 * torch.randn(shp, generator=g, dtype=torch.float32)
                t = base.to(device=self.device, dtype=dt)
            elif a.kind == "probs_simplex":
                raw = torch.randn(shp, generator=g, dtype=torch.float32)
                t = torch.softmax(raw, dim=-1).to(device=self.device, dtype=dt)
            elif a.kind in ("mask_01", "bool_mask"):
                m = torch.rand(shp, generator=g, dtype=torch.float32) > 0.28
                t = m.to(device=self.device, dtype=dt)
            elif a.kind == "target_ids_with_ignore":
                hi = max(2, int(vocab_hint))
                ids = torch.randint(0, hi, shp, generator=g, dtype=torch.int64)
                ign = torch.rand(shp, generator=g) < 0.15
                ids = torch.where(ign, torch.full_like(ids, -100), ids)
                t = ids.to(device=self.device, dtype=dt)
            elif a.kind in ("index_ids", "token_ids", "expert_ids", "positions"):
                hi = max(2, int(a.vocab_or_num_classes))
                ids = torch.randint(0, hi, shp, generator=g, dtype=torch.int64)
                t = ids.to(device=self.device, dtype=dt)
            else:
                if dt == torch.bool:
                    t = (torch.rand(shp, generator=g) > 0.5).to(device=self.device)
                elif not dt.is_floating_point:
                    t = torch.randint(0, max(2, int(a.vocab_or_num_classes)), shp, generator=g, dtype=torch.int64).to(
                        device=self.device, dtype=dt
                    )
                else:
                    t = (torch.randn(shp, generator=g, dtype=torch.float32) * 0.85).to(device=self.device, dtype=dt)

            t = t.detach()
            t.requires_grad_(bool(a.requires_grad and t.is_floating_point() and t.dtype not in _FP8_DTYPES))
            tensors.append(t)
        return tensors

    def _input_has_fp64_directional_sensitivity(
        self,
        candidate_fn: Callable[..., Any],
        raw_inputs: Sequence[torch.Tensor],
        arg_index: int,
    ) -> bool:
        """Check via a tiny `1e-5` FP64 directional perturbation whether `candidate_fn` smoothly depends on `raw_inputs[arg_index]`."""
        target = raw_inputs[arg_index]
        if not isinstance(target, torch.Tensor) or not target.is_floating_point() or target.numel() == 0:
            return False
        try:
            eps = 1e-5
            g = torch.Generator(device="cpu").manual_seed(771133 + arg_index)
            direction = (torch.randn(target.shape, generator=g, dtype=torch.float64) * 0.5 + 0.25).to(device="cpu")
            req_none = [False] * len(raw_inputs)
            base_cpu = [t.detach().to("cpu") for t in raw_inputs]
            pert_cpu = list(base_cpu)
            t_cpu64 = base_cpu[arg_index].to(torch.float64) + eps * direction
            # Evaluate in lifted FP64 so low-bit BF16/FP16 quantization doesn't swallow the 1e-5 probe
            pert_cpu[arg_index] = t_cpu64
            base_cpu_lifted = list(base_cpu)
            base_cpu_lifted[arg_index] = base_cpu[arg_index].to(torch.float64)
            with torch.no_grad():
                y0, _ = execute_automatic_fp64_reference(
                    candidate_fn, base_cpu_lifted, req_none, exec_device="cpu", compute_backward=False
                )
                y1, _ = execute_automatic_fp64_reference(
                    candidate_fn, pert_cpu, req_none, exec_device="cpu", compute_backward=False
                )
            if not (y0.is_floating_point() and y1.is_floating_point()):
                return False
            if bool(torch.isnan(y0).any() or torch.isnan(y1).any()):
                return False
            dir_deriv = float(((y1 - y0).abs().max().item()) / eps) if y0.numel() > 0 else 0.0
            return dir_deriv > 1e-3
        except Exception:
            return False

    def _compare_against_fp64(
        self,
        ref_fn_or_module: Callable[..., Any],
        candidate_fn: Callable[..., Any],
        contract: SubgraphContract,
        raw_inputs: list[torch.Tensor],
        *,
        strided_grad_out: bool = False,
        check_backward: bool = True,
    ) -> dict[str, Any]:
        bad_dt = self._validate_contract_dtypes(contract, raw_inputs)
        if bad_dt is not None:
            return {"passed": False, "verdict": "UNSUPPORTED_DTYPE", "reason": bad_dt}

        atol, rtol = self.silicon.tolerance_for(contract.precision_tier)
        req_flags = [
            bool(a.requires_grad and (not contract.forward_only) and raw_inputs[i].is_floating_point() and raw_inputs[i].dtype not in _FP8_DTYPES)
            for i, a in enumerate(contract.args)
        ]
        do_bwd = bool(check_backward and (not contract.forward_only) and any(req_flags))

        cand_in = [
            clone_preserving_exact_strides(t, requires_grad=req_flags[i], poison_fill=3.25)
            for i, t in enumerate(raw_inputs)
        ]
        out_cand = candidate_fn(*cand_in)
        if isinstance(out_cand, (tuple, list)):
            out_cand = out_cand[0]
        if not isinstance(out_cand, torch.Tensor):
            return {"passed": False, "reason": f"Candidate returned non-Tensor: {type(out_cand).__name__}"}
        if out_cand.dtype not in ALLOWED_DTYPE_SET:
            return {"passed": False, "verdict": "UNSUPPORTED_DTYPE", "reason": f"UNSUPPORTED_DTYPE output: {out_cand.dtype}"}

        g_seed = torch.Generator(device="cpu").manual_seed(918273)
        if out_cand.is_floating_point():
            up_dtype = torch.float32 if out_cand.dtype in _FP8_DTYPES else out_cand.dtype
            up_raw = (torch.randn(out_cand.shape, generator=g_seed, dtype=torch.float32) * 0.85 - 0.15).to(
                device=self.device, dtype=up_dtype
            )
        else:
            up_raw = None
            do_bwd = False

        out64, grads64, ref_prov = self.ref_backend.run_reference(
            ref_fn_or_module,
            raw_inputs,
            req_flags,
            candidate_device=self.device,
            upstream_grad_raw=up_raw,
            compute_backward=do_bwd,
        )

        if tuple(out_cand.shape) != tuple(out64.shape):
            return {
                "passed": False,
                "reason": f"Output shape mismatch: {tuple(out_cand.shape)} != {tuple(out64.shape)}",
                "reference_provenance": ref_prov,
            }

        if not out_cand.is_floating_point():
            exact_ok = bool(torch.equal(out_cand.detach().to(torch.int64), out64.detach().to(torch.int64)))
            if not exact_ok:
                return {"passed": False, "reason": "Exact integer/boolean output mismatch vs reference", "reference_provenance": ref_prov}
            return {"passed": True, "fwd_max_err": 0.0, "bwd_max_err": 0.0, "reference_provenance": ref_prov}

        out_cand64 = (
            out_cand.detach().to(torch.float32).to(torch.float64)
            if out_cand.dtype in _FP8_DTYPES
            else out_cand.detach().to(torch.float64)
        )
        if bool(torch.isnan(out_cand64).any() or torch.isinf(out_cand64).any()):
            return {"passed": False, "reason": "Non-finite NaN/Inf in candidate forward output", "reference_provenance": ref_prov}

        diff_fwd = torch.abs(out_cand64 - out64)
        max_fwd_err = float(diff_fwd.max().item()) if diff_fwd.numel() > 0 else 0.0
        rms_fwd = torch.sqrt(torch.mean(out64 ** 2, dim=-1, keepdim=True)) if out64.ndim >= 1 else torch.abs(out64)
        fwd_scale = torch.maximum(torch.abs(out64), rms_fwd)
        tol_fwd = atol + rtol * fwd_scale
        if bool((diff_fwd > tol_fwd).any()):
            return {
                "passed": False,
                "reason": f"Forward error vs FP64 exceeded tolerance (max_err={max_fwd_err:.6g}, atol={atol}, rtol={rtol})",
                "fwd_max_err": max_fwd_err,
                "reference_provenance": ref_prov,
            }

        max_bwd_err = 0.0
        if do_bwd and up_raw is not None:
            has_nonzero_ref_grad = any(
                (g is not None and g.numel() > 0 and float(g.abs().max().item()) > 1e-12) for g in grads64
            )
            if has_nonzero_ref_grad and (not out_cand.requires_grad or out_cand.grad_fn is None):
                return {
                    "passed": False,
                    "reason": "Autograd detachment detected: candidate output lost grad_fn (requires_grad=False)",
                    "fwd_max_err": max_fwd_err,
                    "reference_provenance": ref_prov,
                }

            if out_cand.requires_grad:
                up_cand = up_raw.clone()
                if strided_grad_out and up_cand.ndim >= 1 and up_cand.numel() > 1:
                    up_cand = make_noncontiguous_strided_view(up_cand, mode="transposed_outer", poison_fill=-9.25)
                out_cand.backward(up_cand)

            for i, spec in enumerate(contract.args):
                if not req_flags[i]:
                    continue
                ref_g64 = grads64[i]
                ref_g_max = (
                    float(ref_g64.abs().max().item())
                    if (ref_g64 is not None and ref_g64.numel() > 0)
                    else 0.0
                )
                if ref_g64 is None:
                    ref_g64 = torch.zeros_like(cand_in[i], dtype=torch.float64)
                g_c = cand_in[i].grad
                if g_c is None:
                    if ref_g_max > 1e-12:
                        return {
                            "passed": False,
                            "reason": f"Autograd detachment detected: missing backward gradient on `{spec.name}`",
                            "fwd_max_err": max_fwd_err,
                            "reference_provenance": ref_prov,
                        }
                    if not strided_grad_out and self._input_has_fp64_directional_sensitivity(candidate_fn, raw_inputs, i):
                        return {
                            "passed": False,
                            "reason": (
                                f"Autograd detachment detected: `{spec.name}` influences forward output "
                                "in FP64 directional probe but backward gradient was detached (None)"
                            ),
                            "fwd_max_err": max_fwd_err,
                            "reference_provenance": ref_prov,
                        }
                    continue
                g_c64 = g_c.detach().to(torch.float64)
                if bool(torch.isnan(g_c64).any() or torch.isinf(g_c64).any()):
                    return {
                        "passed": False,
                        "reason": f"Non-finite NaN/Inf in backward gradient of `{spec.name}`",
                        "reference_provenance": ref_prov,
                    }
                cand_g_max = float(g_c64.abs().max().item()) if g_c64.numel() > 0 else 0.0
                if ref_g_max > 1e-5 and cand_g_max == 0.0:
                    return {
                        "passed": False,
                        "reason": f"Autograd detachment detected: zeroed gradient on `{spec.name}` vs non-zero FP64 Jacobian (max={ref_g_max:.4g})",
                        "reference_provenance": ref_prov,
                    }
                if cand_g_max == 0.0 and ref_g_max <= 1e-12 and not strided_grad_out:
                    if self._input_has_fp64_directional_sensitivity(candidate_fn, raw_inputs, i):
                        return {
                            "passed": False,
                            "reason": (
                                f"Autograd detachment detected: `{spec.name}` influences forward output "
                                "in FP64 directional probe but backward gradient was zeroed/detached"
                            ),
                            "fwd_max_err": max_fwd_err,
                            "reference_provenance": ref_prov,
                        }
                g_diff = torch.abs(g_c64 - ref_g64)
                cur_err = float(g_diff.max().item()) if g_diff.numel() > 0 else 0.0
                max_bwd_err = max(max_bwd_err, cur_err)
                row_rms = torch.sqrt(torch.mean(ref_g64 ** 2, dim=-1, keepdim=True)) if ref_g64.ndim >= 1 else torch.abs(ref_g64)
                g_scale = torch.maximum(torch.abs(ref_g64), row_rms)
                g_tol = (atol * 1.5) + (rtol * 1.5) * g_scale
                if bool((g_diff > g_tol).any()):
                    return {
                        "passed": False,
                        "reason": f"Backward gradient error on `{spec.name}` vs FP64 exceeded tolerance (max_bwd_err={cur_err:.6g})",
                        "fwd_max_err": max_fwd_err,
                        "bwd_max_err": max_bwd_err,
                        "reference_provenance": ref_prov,
                    }

        return {
            "passed": True,
            "fwd_max_err": max_fwd_err,
            "bwd_max_err": max_bwd_err,
            "reference_provenance": ref_prov,
        }

    def run_happy_path_only(
        self,
        ref_fn_or_module: Callable[..., Any],
        candidate_fn: Callable[..., Any],
        contract: SubgraphContract,
    ) -> dict[str, Any]:
        bad_dt = self._validate_contract_dtypes(contract)
        if bad_dt is not None:
            return {"passed": False, "verdict": "UNSUPPORTED_DTYPE", "reason": bad_dt}
        try:
            inp = self.make_inputs(contract, "test_shape", seed=101)
            return self._compare_against_fp64(ref_fn_or_module, candidate_fn, contract, inp)
        except Exception as exc:
            return {"passed": False, "reason": f"{type(exc).__name__}: {scrub_secrets(str(exc))[:260]}"}

    def run_all_12_gates(
        self,
        ref_fn_or_module: Callable[..., Any],
        candidate_fn: Callable[..., Any],
        contract: SubgraphContract,
    ) -> dict[str, Any]:
        """Execute all 12 Universal Verification Gates (`G01..G12`)."""
        bad_dt = self._validate_contract_dtypes(contract)
        if bad_dt is not None:
            return {
                "verdict": "UNSUPPORTED_DTYPE",
                "all_12_passed": False,
                "gates_passed": 0,
                "gates_total": 12,
                "silicon_id": self.silicon.silicon_id,
                "reference_provenance": self.ref_backend.provenance_tag,
                "failed_gates": {"DTYPE_GATE": bad_dt},
                "gate_details": {},
            }

        gates: dict[str, dict[str, Any]] = {}
        observed_unsupported = False

        def _wrap_gate(gid: str, fn: Callable[[], dict[str, Any]]) -> None:
            nonlocal observed_unsupported
            try:
                res = fn()
                if res.get("verdict") == "UNSUPPORTED_DTYPE":
                    observed_unsupported = True
                gates[gid] = res
            except Exception as exc:
                gates[gid] = {"passed": False, "reason": f"{type(exc).__name__}: {scrub_secrets(str(exc))[:280]}"}

        # G01: Contiguous Happy-Path Forward + Backward
        _wrap_gate(
            "G01_Contiguous_Happy_FwdBwd",
            lambda: self._compare_against_fp64(
                ref_fn_or_module, candidate_fn, contract, self.make_inputs(contract, "test_shape", 101)
            ),
        )

        # G02: Odd / Prime Non-Power-of-2 Tail Shapes
        _wrap_gate(
            "G02_Odd_Prime_Tail_Shapes",
            lambda: self._compare_against_fp64(
                ref_fn_or_module, candidate_fn, contract, self.make_inputs(contract, "odd_shape", 202)
            ),
        )

        # G03: True 1D/2D/3D/4D/5D Non-Contiguous Transposed & Strided Views
        def _g03() -> dict[str, Any]:
            base = self.make_inputs(contract, "test_shape", 303)
            # Sub-check A: Transposed/permuted outer non-contiguous layout (catches 3D/4D KV & attention stride bugs!)
            strided_outer = []
            for t, spec in zip(base, contract.args):
                v = make_noncontiguous_strided_view(t, mode="transposed_outer", poison_fill=5.5)
                v = v.detach()
                v.requires_grad_(bool(spec.requires_grad and v.is_floating_point() and v.dtype not in _FP8_DTYPES))
                strided_outer.append(v)
            r_outer = self._compare_against_fp64(ref_fn_or_module, candidate_fn, contract, strided_outer)
            if not r_outer.get("passed"):
                return {**r_outer, "reason": f"[Transposed/Outer-Strided {tuple(t.ndim for t in base)}D] {r_outer.get('reason')}"}

            # Sub-check B: Inner+Outer step-2 strided slice ([::2, ..., ::2])
            strided_all = []
            for t, spec in zip(base, contract.args):
                v2 = make_noncontiguous_strided_view(t, mode="step2_all_axes", poison_fill=-4.25)
                v2 = v2.detach()
                v2.requires_grad_(bool(spec.requires_grad and v2.is_floating_point() and v2.dtype not in _FP8_DTYPES))
                strided_all.append(v2)
            r_all = self._compare_against_fp64(ref_fn_or_module, candidate_fn, contract, strided_all)
            if not r_all.get("passed"):
                return {**r_all, "reason": f"[Step2-All-Axes {tuple(t.ndim for t in base)}D] {r_all.get('reason')}"}
            return r_outer

        _wrap_gate("G03_NonContiguous_1D_to_5D_Strided_Views", _g03)

        # G04: Caller Immutability + Byte-Exact uint8 Snapshot + 128-Element Neighbor Canary Guard
        def _g04() -> dict[str, Any]:
            base = self.make_inputs(contract, "test_shape", 404)
            canary_records = []
            views = []
            pre_versions = []
            pre_bytes = []
            pad = 128
            for t, spec in zip(base, contract.args):
                flat_n = t.numel()
                backing = _alloc_filled_like_dtype((flat_n + 2 * pad,), -7.75, t.dtype, self.device)
                left_expected = _raw_bytes_snapshot(backing[:pad])
                right_expected = _raw_bytes_snapshot(backing[pad + flat_n :])
                interior = backing[pad : pad + flat_n].view(t.shape)
                interior.copy_(t.detach())
                v = interior.detach()
                v.requires_grad_(bool(spec.requires_grad and (not contract.forward_only) and v.is_floating_point() and v.dtype not in _FP8_DTYPES))
                canary_records.append((spec.name, backing, pad, flat_n, left_expected, right_expected))
                views.append(v)
                pre_versions.append(v._version)
                pre_bytes.append(_raw_bytes_snapshot(v))

            out = candidate_fn(*views)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if (not contract.forward_only) and out.is_floating_point() and out.requires_grad:
                out.sum().backward()

            for idx, (name, backing, pad_n, flat_n, left_exp, right_exp) in enumerate(canary_records):
                post_ver = views[idx]._version
                post_b = _raw_bytes_snapshot(views[idx])
                if post_ver != pre_versions[idx] or not torch.equal(post_b, pre_bytes[idx]):
                    return {
                        "passed": False,
                        "reason": f"Caller input `{name}` mutated in-place (version {pre_versions[idx]}->{post_ver})",
                    }
                left_now = _raw_bytes_snapshot(backing[:pad_n])
                right_now = _raw_bytes_snapshot(backing[pad_n + flat_n :])
                if not (torch.equal(left_now, left_exp) and torch.equal(right_now, right_exp)):
                    return {
                        "passed": False,
                        "reason": f"Out-of-bounds neighbor write corrupted storage canary adjacent to `{name}`",
                    }
            return {"passed": True}

        _wrap_gate("G04_Caller_Immutability_And_Canary_Guard", _g04)

        # G05: All-Zero Rows / Sub-Blocks (`0/0 = NaN` Division & Dynamic Scale Guard)
        def _g05() -> dict[str, Any]:
            inp = self.make_inputs(contract, "test_shape", 505)
            for t, spec in zip(inp, contract.args):
                if spec.kind in ("activation", "logits", "logprobs", "qkv", "kv_cache") and t.ndim >= 2 and t.is_floating_point():
                    with torch.no_grad():
                        if t.dtype in _FP8_DTYPES:
                            z = torch.zeros_like(t, dtype=torch.float32)
                            t.copy_(z.to(t.dtype))
                        else:
                            t[: max(1, t.shape[0] // 2)].zero_()
            return self._compare_against_fp64(ref_fn_or_module, candidate_fn, contract, inp)

        _wrap_gate("G05_All_Zero_Rows_Div0_Guard", _g05)

        # G06: Extreme Dynamic Range (`exp`/`tanh` Overflow & FP8 Saturation Guard)
        def _g06() -> dict[str, Any]:
            inp = self.make_inputs(contract, "test_shape", 606)
            qkv_seen = 0
            for t, spec in zip(inp, contract.args):
                if not t.is_floating_point() or t.dtype in _FP8_DTYPES:
                    continue
                if spec.kind in ("activation", "logits") and t.ndim >= 2:
                    with torch.no_grad():
                        flat_lead = t.view(-1, t.shape[-1])
                        flat_lead[0, 0::2].fill_(85.0)
                        flat_lead[0, 1::2].fill_(-85.0)
                        if flat_lead.shape[0] > 1:
                            flat_lead[1].fill_(-85.0)
                elif spec.kind in ("qkv", "kv_cache") and qkv_seen < 2 and t.ndim >= 2:
                    # Aligned single-coordinate ±32.0 spike on Q[-1, 0] and K[-1, 0] creates an isolated
                    # >+120.0 attention logit (>88.72 FP32 exp overflow) cleanly separated from all other keys.
                    qkv_seen += 1
                    with torch.no_grad():
                        flat_lead = t.view(-1, t.shape[-1])
                        flat_lead[-1].zero_()
                        flat_lead[-1, 0] = 32.0
                elif spec.kind == "logprobs" and t.ndim >= 2:
                    with torch.no_grad():
                        flat_lead = t.view(-1, t.shape[-1])
                        flat_lead[0].fill_(-35.0)
                        if flat_lead.shape[0] > 1:
                            flat_lead[1].fill_(0.0)
            return self._compare_against_fp64(ref_fn_or_module, candidate_fn, contract, inp)

        _wrap_gate("G06_Extreme_Dynamic_Range_NoOverflow", _g06)

        # G07: NaN-Poisoned Adjacent Storage & Masked Padding Isolation
        def _g07() -> dict[str, Any]:
            base = self.make_inputs(contract, "test_shape", 707)
            mask_tensor: Optional[torch.Tensor] = None
            for t, spec in zip(base, contract.args):
                if spec.kind in ("mask_01", "bool_mask"):
                    mask_tensor = t.detach()

            poisoned_views = []
            for t, spec in zip(base, contract.args):
                if t.is_floating_point() and t.dtype not in _FP8_DTYPES:
                    flat_n = t.numel()
                    pad = 64
                    backing = torch.full((flat_n + 2 * pad,), float("nan"), dtype=t.dtype, device=self.device)
                    v = backing[pad : pad + flat_n].view(t.shape)
                    v.copy_(t.detach())
                    if (
                        mask_tensor is not None
                        and not spec.requires_grad
                        and spec.kind in ("logprobs", "activation")
                        and tuple(v.shape) == tuple(mask_tensor.shape)
                    ):
                        if mask_tensor.is_floating_point():
                            m_bool = mask_tensor > 0.5
                        elif mask_tensor.dtype == torch.bool:
                            m_bool = mask_tensor
                        else:
                            m_bool = mask_tensor > 0
                        v.masked_fill_(~m_bool, float("nan"))
                    v = v.detach()
                    v.requires_grad_(bool(spec.requires_grad and (not contract.forward_only)))
                    poisoned_views.append(v)
                else:
                    poisoned_views.append(t)
            return self._compare_against_fp64(ref_fn_or_module, candidate_fn, contract, poisoned_views)

        _wrap_gate("G07_NaN_Poisoned_Adjacent_And_Masked_Padding", _g07)

        # G08: All-Masked / 100% `ignore_index=-100` / Single-Batch Degenerate Boundary
        def _g08() -> dict[str, Any]:
            inp = self.make_inputs(contract, "test_shape", 808)
            has_mask_or_ignore = False
            for t, spec in zip(inp, contract.args):
                if spec.kind in ("mask_01", "bool_mask"):
                    has_mask_or_ignore = True
                    with torch.no_grad():
                        t.zero_()
                elif spec.kind == "target_ids_with_ignore":
                    has_mask_or_ignore = True
                    with torch.no_grad():
                        t.fill_(-100)
            if not has_mask_or_ignore:
                lead_dims = [t.shape[0] for t in inp if t.ndim >= 2]
                can_slice_b1 = bool(lead_dims) and len(set(lead_dims)) == 1
                if can_slice_b1:
                    b0 = lead_dims[0]
                    single_in = []
                    for t, spec in zip(inp, contract.args):
                        s = t[:1].detach().clone() if (t.ndim >= 2 and t.shape[0] == b0) else t.detach().clone()
                        s.requires_grad_(bool(spec.requires_grad and (not contract.forward_only) and s.is_floating_point() and s.dtype not in _FP8_DTYPES))
                        single_in.append(s)
                    inp = single_in
            return self._compare_against_fp64(ref_fn_or_module, candidate_fn, contract, inp)

        _wrap_gate("G08_All_Masked_Or_SingleBatch_Boundary", _g08)

        # G09: Strided Asymmetric Upstream Backward Gradient (`1D..5D`)
        _wrap_gate(
            "G09_Strided_Asymmetric_Upstream_Grad",
            lambda: self._compare_against_fp64(
                ref_fn_or_module,
                candidate_fn,
                contract,
                self.make_inputs(contract, "test_shape", 909),
                strided_grad_out=True,
            ),
        )

        # G10: Pre-Dirtied Allocator Twin-Run Determinism
        def _g10() -> dict[str, Any]:
            inp_a = self.make_inputs(contract, "test_shape", 1010)
            req_flags = [
                bool(a.requires_grad and (not contract.forward_only) and inp_a[i].is_floating_point() and inp_a[i].dtype not in _FP8_DTYPES)
                for i, a in enumerate(contract.args)
            ]
            inp_b = [clone_preserving_exact_strides(t, requires_grad=req_flags[i]) for i, t in enumerate(inp_a)]
            if str(self.device).startswith("cuda") and torch.cuda.is_available():
                junk1 = torch.full((4 * 1024 * 1024,), 999.25, device=self.device, dtype=torch.float32)
                del junk1
            out_a = candidate_fn(*inp_a)
            if isinstance(out_a, (tuple, list)):
                out_a = out_a[0]
            if any(req_flags) and out_a.is_floating_point() and out_a.requires_grad:
                out_a.sum().backward()

            if str(self.device).startswith("cuda") and torch.cuda.is_available():
                junk2 = torch.full((4 * 1024 * 1024,), -333.75, device=self.device, dtype=torch.float32)
                del junk2
            out_b = candidate_fn(*inp_b)
            if isinstance(out_b, (tuple, list)):
                out_b = out_b[0]
            if any(req_flags) and out_b.is_floating_point() and out_b.requires_grad:
                out_b.sum().backward()

            if out_a.is_floating_point():
                fa = out_a.detach().to(torch.float32)
                fb = out_b.detach().to(torch.float32)
                max_d = float((fa - fb).abs().max().item()) if fa.numel() > 0 else 0.0
                if max_d > 1e-6:
                    return {"passed": False, "reason": f"Non-deterministic forward output across dirty-allocator runs (max_diff={max_d})"}
            else:
                if not torch.equal(out_a.detach(), out_b.detach()):
                    return {"passed": False, "reason": "Non-deterministic integer/boolean forward output"}

            for idx, (ta, tb, spec) in enumerate(zip(inp_a, inp_b, contract.args)):
                if req_flags[idx] and ta.grad is not None and tb.grad is not None:
                    gd = float((ta.grad.detach().float() - tb.grad.detach().float()).abs().max().item())
                    if gd > 1e-4:
                        return {"passed": False, "reason": f"Non-deterministic backward grad on `{spec.name}` (max_diff={gd})"}
            return {"passed": True}

        _wrap_gate("G10_Determinism_PreDirtied_Allocator", _g10)

        # G11: `torch.no_grad()` Inference Call on Grad-Enabled Inputs
        def _g11() -> dict[str, Any]:
            inp = self.make_inputs(contract, "test_shape", 1111)
            with torch.no_grad():
                return self._compare_against_fp64(ref_fn_or_module, candidate_fn, contract, inp, check_backward=False)

        _wrap_gate("G11_NoGrad_Inference_On_GradInputs", _g11)

        # G12: Full Production-Shape Exact FP64 Forward + Backward Gate
        _wrap_gate(
            "G12_Production_Shape_FwdBwd_Equivalence",
            lambda: self._compare_against_fp64(
                ref_fn_or_module, candidate_fn, contract, self.make_inputs(contract, "prod_shape", 1212)
            ),
        )

        passed_count = sum(1 for v in gates.values() if v.get("passed"))
        failed_gates = {k: v.get("reason", "failed") for k, v in gates.items() if not v.get("passed")}
        verdict = (
            "UNSUPPORTED_DTYPE"
            if observed_unsupported
            else ("VERIFIED_12_OF_12" if passed_count == 12 else "FAILED_VERIFICATION")
        )
        return {
            "verdict": verdict,
            "all_12_passed": passed_count == 12,
            "gates_passed": passed_count,
            "gates_total": 12,
            "silicon_id": self.silicon.silicon_id,
            "reference_provenance": self.ref_backend.provenance_tag,
            "failed_gates": failed_gates,
            "gate_details": gates,
        }

    def benchmark_cold_l2(
        self,
        fn: Callable[..., Any],
        contract: SubgraphContract,
        *,
        warmup: int = 5,
        iters: int = 15,
    ) -> dict[str, Any]:
        """Measure Cold-L2 cache-flushed latency (`ms`), IQR, peak allocated VRAM (`MB`), & effective `GB/s`."""
        inp = self.make_inputs(contract, "prod_shape", seed=4242)
        do_bwd = (not contract.forward_only) and any(
            a.requires_grad and inp[i].is_floating_point() and inp[i].dtype not in _FP8_DTYPES
            for i, a in enumerate(contract.args)
        )
        out0 = fn(*inp)
        if isinstance(out0, (tuple, list)):
            out0 = out0[0]
        up_grad = torch.ones_like(out0) if (do_bwd and out0.is_floating_point()) else None
        if do_bwd and up_grad is not None and out0.requires_grad:
            out0.backward(up_grad)
            for t in inp:
                if t.grad is not None:
                    t.grad = None

        if not (str(self.device).startswith("cuda") and torch.cuda.is_available()):
            t0 = time.perf_counter()
            out = fn(*inp)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if do_bwd and up_grad is not None and out.requires_grad:
                out.backward(up_grad)
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "median_ms": round(ms, 5),
                "p25_ms": round(ms, 5),
                "p75_ms": round(ms, 5),
                "iqr_ms": 0.0,
                "peak_mem_mb": 0.0,
                "effective_gbps": 0.0,
                "l2_flush_mb": 0,
            }

        flush_ints = max(32 * 1024 * 1024, self.silicon.l2_flush_bytes // 4)
        l2_flush = torch.empty((flush_ints,), dtype=torch.int32, device=self.device)

        for _ in range(warmup):
            for t in inp:
                if t.grad is not None:
                    t.grad = None
            out = fn(*inp)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if do_bwd and up_grad is not None and out.requires_grad:
                out.backward(up_grad)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()

        times_ms: list[float] = []
        for i in range(iters):
            for t in inp:
                if t.grad is not None:
                    t.grad = None
            l2_flush.fill_(i + 1)
            torch.cuda.synchronize()
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            out = fn(*inp)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if do_bwd and up_grad is not None and out.requires_grad:
                out.backward(up_grad)
            ev_e.record()
            torch.cuda.synchronize()
            times_ms.append(float(ev_s.elapsed_time(ev_e)))

        peak_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_alloc) / (1024.0 * 1024.0))
        del l2_flush
        ts = sorted(times_ms)
        med = ts[len(ts) // 2]
        q25 = ts[len(ts) // 4]
        q75 = ts[(3 * len(ts)) // 4]
        eff_gbps = (contract.approx_io_bytes_prod / 1e9) / max(med / 1000.0, 1e-9)
        return {
            "median_ms": round(med, 5),
            "p25_ms": round(q25, 5),
            "p75_ms": round(q75, 5),
            "iqr_ms": round(q75 - q25, 5),
            "peak_mem_mb": round(peak_mb, 3),
            "effective_gbps": round(eff_gbps, 2),
            "l2_flush_mb": self.silicon.l2_flush_bytes // (1024 * 1024),
        }


def run_isolated_subprocess_evaluation(
    worker_script: str,
    payload: dict[str, Any],
    *,
    timeout_seconds: float = 120.0,
    triton_cache_dir: Optional[str] = None,
    python_executable: Optional[str] = None,
) -> dict[str, Any]:
    """Execute candidate evaluation in a zero-secret subprocess; timeouts fail closed (`INCONCLUSIVE_TIMEOUT`)."""
    py_exe = python_executable or sys.executable
    clean_env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "CUDA_HOME": os.environ.get("CUDA_HOME", "/usr/local/cuda"),
    }
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        clean_env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    if triton_cache_dir:
        clean_env["TRITON_CACHE_DIR"] = triton_cache_dir

    try:
        proc = subprocess.run(
            [py_exe, "-c", worker_script],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            env=clean_env,
        )
    except subprocess.TimeoutExpired:
        return {
            "verdict": "INCONCLUSIVE_TIMEOUT",
            "syntax_or_import_ok": False,
            "all_12_passed": False,
            "gates_passed": 0,
            "gates_total": 12,
            "failed_gates": {
                "SUBPROCESS_TIMEOUT": f"INCONCLUSIVE_TIMEOUT: candidate exceeded {timeout_seconds:.1f}s fail-closed limit"
            },
            "perf": None,
        }

    out = proc.stdout or ""
    err = proc.stderr or ""
    if "CRUXIA_B64_BEGIN" not in out:
        return {
            "verdict": "SUBPROCESS_CRASH",
            "syntax_or_import_ok": False,
            "all_12_passed": False,
            "gates_passed": 0,
            "gates_total": 12,
            "failed_gates": {
                "SUBPROCESS_CRASH": f"rc={proc.returncode}: {scrub_secrets((err or out)[-500:])}"
            },
            "perf": None,
        }

    b64 = out.split("CRUXIA_B64_BEGIN", 1)[1].split("CRUXIA_B64_END", 1)[0].strip()
    return json.loads(base64.b64decode(b64).decode("utf-8"))
