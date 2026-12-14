"""Per-Silicon Precision Contracts & Hardware Warp/Wavefront Parameterization.

Replaces single global Hopper FP8 tolerances with explicit per-vendor silicon contracts:
  - `nvidia_sm80_ampere` (`A100` 40GB/80GB): 32-lane warps, native `fp16`/`bf16`/`tf32`/`fp32`,
    software/emulated `nvidia_e4m3fn` (`has_native_fp8_tensor_cores=False`).
  - `nvidia_sm89_ada` (`L40S` 48GB): 32-lane warps, native `nvidia_e4m3fn` `[-448.0, 448.0]`.
  - `nvidia_sm90_hopper` (`H100` 80GB / `H200` 141GB): 32-lane warps, native `nvidia_e4m3fn` `[-448.0, 448.0]`.
  - `nvidia_sm100_blackwell` (`B200` 180GB/192GB): 32-lane warps, native `nvidia_e4m3fn` `[-448.0, 448.0]`.
  - `amd_gfx942_mi300x` (`AMD MI300X` 192GB): 64-lane wavefronts, `amd_e4m3fnuz` `[-240.0, 240.0]`
    dynamic-scale clamping + `0x80` negative-zero/NaN canonicalization.
  - `aws_trn1_trn2_neuron` (`AWS Trainium` NeuronCore-v2/v3): explicit `128x128` systolic array,
    `has_on_chip_fp64=False` (mandatory `HostCPUExactFP64Bridge`), `trainium_cfp8` placeholder contract.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import platform
from typing import Any, Optional, Sequence
import torch


@dataclass(frozen=True)
class SiliconPrecisionContract:
    silicon_id: str
    vendor: str
    arch_code: str
    display_name: str
    warp_or_wavefront_width: int  # 32 on NVIDIA SIMT, 64 on AMD CDNA3, 128 systolic lane on Neuron
    has_on_chip_fp64: bool
    requires_host_cpu_fp64_bridge: bool
    has_native_fp8_tensor_cores: bool
    fp8_format_name: str  # "nvidia_e4m3fn" | "amd_e4m3fnuz" | "trainium_cfp8"
    fp8_max_representable: float  # 448.0 for E4M3FN, 240.0 for E4M3FNUZ / cFP8
    fp8_hex_0x80_is_nan: bool  # True on AMD FNUZ (no -0.0), False on NVIDIA E4M3FN
    fp8_stochastic_rounding_default: bool
    l2_flush_bytes: int
    tolerances: dict[str, tuple[float, float]]  # tier -> (atol, rtol)

    def tolerance_for(self, precision_tier: str) -> tuple[float, float]:
        tier = precision_tier.lower().strip()
        if tier in self.tolerances:
            return self.tolerances[tier]
        if tier in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e4m3fnuz", "cfp8"):
            return self.tolerances["fp8"]
        if tier in ("bfloat16", "bf16"):
            return self.tolerances["bf16"]
        if tier in ("float16", "fp16", "half"):
            return self.tolerances["fp16"]
        if tier in ("float32", "fp32"):
            return self.tolerances["fp32"]
        if tier in ("int32", "int64", "bool"):
            return (0.0, 0.0)
        raise KeyError(f"Unsupported precision_tier {precision_tier!r} on {self.silicon_id}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tolerances"] = {k: [v[0], v[1]] for k, v in self.tolerances.items()}
        return d


SILICON_CONTRACTS: dict[str, SiliconPrecisionContract] = {
    "nvidia_sm80_ampere": SiliconPrecisionContract(
        silicon_id="nvidia_sm80_ampere",
        vendor="NVIDIA",
        arch_code="sm_80",
        display_name="NVIDIA A100 (Ampere)",
        warp_or_wavefront_width=32,
        has_on_chip_fp64=True,
        requires_host_cpu_fp64_bridge=False,
        has_native_fp8_tensor_cores=False,
        fp8_format_name="nvidia_e4m3fn",
        fp8_max_representable=448.0,
        fp8_hex_0x80_is_nan=False,
        fp8_stochastic_rounding_default=False,
        l2_flush_bytes=128 * 1024 * 1024,  # 128 MB (>3x A100 40MB L2)
        tolerances={
            "fp32": (1.5e-4, 1.5e-4),
            "fp16": (5.0e-3, 5.0e-3),
            "bf16": (2.0e-2, 2.0e-2),
            "fp8": (1.0e-1, 1.4e-1),
        },
    ),
    "nvidia_sm89_ada": SiliconPrecisionContract(
        silicon_id="nvidia_sm89_ada",
        vendor="NVIDIA",
        arch_code="sm_89",
        display_name="NVIDIA L40S (Ada Lovelace)",
        warp_or_wavefront_width=32,
        has_on_chip_fp64=True,
        requires_host_cpu_fp64_bridge=False,
        has_native_fp8_tensor_cores=True,
        fp8_format_name="nvidia_e4m3fn",
        fp8_max_representable=448.0,
        fp8_hex_0x80_is_nan=False,
        fp8_stochastic_rounding_default=False,
        l2_flush_bytes=256 * 1024 * 1024,  # 256 MB (>2.6x L40S 96MB L2)
        tolerances={
            "fp32": (1.5e-4, 1.5e-4),
            "fp16": (5.0e-3, 5.0e-3),
            "bf16": (2.0e-2, 2.0e-2),
            "fp8": (1.0e-1, 1.4e-1),
        },
    ),
    "nvidia_sm90_hopper": SiliconPrecisionContract(
        silicon_id="nvidia_sm90_hopper",
        vendor="NVIDIA",
        arch_code="sm_90",
        display_name="NVIDIA H100 / H200 (Hopper)",
        warp_or_wavefront_width=32,
        has_on_chip_fp64=True,
        requires_host_cpu_fp64_bridge=False,
        has_native_fp8_tensor_cores=True,
        fp8_format_name="nvidia_e4m3fn",
        fp8_max_representable=448.0,
        fp8_hex_0x80_is_nan=False,
        fp8_stochastic_rounding_default=False,
        l2_flush_bytes=256 * 1024 * 1024,  # 256 MB (>5x H100 50MB / >4x H200 60MB L2)
        tolerances={
            "fp32": (1.5e-4, 1.5e-4),
            "fp16": (5.0e-3, 5.0e-3),
            "bf16": (2.0e-2, 2.0e-2),
            "fp8": (1.0e-1, 1.4e-1),
        },
    ),
    "nvidia_sm100_blackwell": SiliconPrecisionContract(
        silicon_id="nvidia_sm100_blackwell",
        vendor="NVIDIA",
        arch_code="sm_100",
        display_name="NVIDIA B200 (Blackwell)",
        warp_or_wavefront_width=32,
        has_on_chip_fp64=True,
        requires_host_cpu_fp64_bridge=False,
        has_native_fp8_tensor_cores=True,
        fp8_format_name="nvidia_e4m3fn",
        fp8_max_representable=448.0,
        fp8_hex_0x80_is_nan=False,
        fp8_stochastic_rounding_default=False,
        l2_flush_bytes=384 * 1024 * 1024,  # 384 MB (>3x Blackwell 126MB L2)
        tolerances={
            "fp32": (1.5e-4, 1.5e-4),
            "fp16": (5.0e-3, 5.0e-3),
            "bf16": (2.0e-2, 2.0e-2),
            "fp8": (1.0e-1, 1.4e-1),
        },
    ),
    "amd_gfx942_mi300x": SiliconPrecisionContract(
        silicon_id="amd_gfx942_mi300x",
        vendor="AMD",
        arch_code="gfx942",
        display_name="AMD Instinct MI300X (CDNA3)",
        warp_or_wavefront_width=64,
        has_on_chip_fp64=True,
        requires_host_cpu_fp64_bridge=False,
        has_native_fp8_tensor_cores=True,
        fp8_format_name="amd_e4m3fnuz",
        fp8_max_representable=240.0,
        fp8_hex_0x80_is_nan=True,
        fp8_stochastic_rounding_default=False,
        l2_flush_bytes=512 * 1024 * 1024,  # 512 MB (>2x MI300X 256MB Infinity Cache)
        tolerances={
            "fp32": (1.5e-4, 1.5e-4),
            "fp16": (5.0e-3, 5.0e-3),
            "bf16": (2.0e-2, 2.0e-2),
            "fp8": (1.1e-1, 1.5e-1),
        },
    ),
    "aws_trn1_trn2_neuron": SiliconPrecisionContract(
        silicon_id="aws_trn1_trn2_neuron",
        vendor="AWS_Annapurna",
        arch_code="neuroncore_v2_v3",
        display_name="AWS Trainium (NeuronCore-v2/v3)",
        warp_or_wavefront_width=128,
        has_on_chip_fp64=False,
        requires_host_cpu_fp64_bridge=True,
        has_native_fp8_tensor_cores=True,
        fp8_format_name="trainium_cfp8",
        fp8_max_representable=240.0,
        fp8_hex_0x80_is_nan=False,
        fp8_stochastic_rounding_default=True,
        l2_flush_bytes=128 * 1024 * 1024,
        tolerances={
            "fp32": (1.5e-4, 1.5e-4),
            "fp16": (5.0e-3, 5.0e-3),
            "bf16": (2.0e-2, 2.0e-2),
            "fp8": (1.25e-1, 1.6e-1),  # Placeholder pending T2 R2 empirical trn1 calibration
        },
    ),
    "apple_mps": SiliconPrecisionContract(
        silicon_id="apple_mps",
        vendor="Apple",
        arch_code="apple_agx",
        display_name="Apple Silicon Metal (MPS / Host-CPU FP64)",
        warp_or_wavefront_width=32,
        has_on_chip_fp64=False,
        requires_host_cpu_fp64_bridge=True,
        has_native_fp8_tensor_cores=False,
        fp8_format_name="nvidia_e4m3fn",
        fp8_max_representable=448.0,
        fp8_hex_0x80_is_nan=False,
        fp8_stochastic_rounding_default=False,
        l2_flush_bytes=64 * 1024 * 1024,
        tolerances={
            "fp32": (1.5e-4, 1.5e-4),
            "fp16": (5.0e-3, 5.0e-3),
            "bf16": (2.0e-2, 2.0e-2),
            "fp8": (1.0e-1, 1.4e-1),
        },
    ),
}


def _make_host_cpu_contract(machine_arch: Optional[str] = None) -> SiliconPrecisionContract:
    mach = (machine_arch or platform.machine() or "generic").strip().lower()
    if mach.startswith("host_cpu_"):
        mach = mach[len("host_cpu_") :]
    sid = f"host_cpu_{mach}"
    return SiliconPrecisionContract(
        silicon_id=sid,
        vendor="Host_CPU",
        arch_code=mach,
        display_name=f"Local Host CPU ({mach})",
        warp_or_wavefront_width=32,
        has_on_chip_fp64=True,
        requires_host_cpu_fp64_bridge=False,
        has_native_fp8_tensor_cores=False,
        fp8_format_name="nvidia_e4m3fn",
        fp8_max_representable=448.0,
        fp8_hex_0x80_is_nan=False,
        fp8_stochastic_rounding_default=False,
        l2_flush_bytes=32 * 1024 * 1024,
        tolerances={
            "fp32": (1.5e-4, 1.5e-4),
            "fp16": (5.0e-3, 5.0e-3),
            "bf16": (2.0e-2, 2.0e-2),
            "fp8": (1.0e-1, 1.4e-1),
        },
    )


for _cpu_arch in ("arm64", "aarch64", "x86_64", "amd64"):
    _c = _make_host_cpu_contract(_cpu_arch)
    SILICON_CONTRACTS[_c.silicon_id] = _c

_ALIASES: dict[str, str] = {
    "a100": "nvidia_sm80_ampere",
    "a100-40gb": "nvidia_sm80_ampere",
    "a100-80gb": "nvidia_sm80_ampere",
    "sm80": "nvidia_sm80_ampere",
    "sm_80": "nvidia_sm80_ampere",
    "l40s": "nvidia_sm89_ada",
    "ada": "nvidia_sm89_ada",
    "sm89": "nvidia_sm89_ada",
    "sm_89": "nvidia_sm89_ada",
    "h100": "nvidia_sm90_hopper",
    "h200": "nvidia_sm90_hopper",
    "hopper": "nvidia_sm90_hopper",
    "sm90": "nvidia_sm90_hopper",
    "sm_90": "nvidia_sm90_hopper",
    "b200": "nvidia_sm100_blackwell",
    "blackwell": "nvidia_sm100_blackwell",
    "sm100": "nvidia_sm100_blackwell",
    "sm_100": "nvidia_sm100_blackwell",
    "mi300x": "amd_gfx942_mi300x",
    "gfx942": "amd_gfx942_mi300x",
    "amd_e4m3fnuz": "amd_gfx942_mi300x",
    "trainium": "aws_trn1_trn2_neuron",
    "trn1": "aws_trn1_trn2_neuron",
    "trn2": "aws_trn1_trn2_neuron",
    "trainium_cfp8": "aws_trn1_trn2_neuron",
    "mps": "apple_mps",
    "apple_agx_metal": "apple_mps",
    "metal": "apple_mps",
}


def detect_available_host_device() -> str:
    """Detect physical device available on this host (`cuda:<gpu_name>`, `apple_mps`, or `host_cpu_<machine>`)."""
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0).strip()}"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "apple_mps"
    mach = (platform.machine() or "generic").strip().lower()
    return f"host_cpu_{mach}"


def detect_executed_device(runtime_tensors: Optional[Sequence[Any]] = None) -> str:
    """Detect the actual physical device on which `runtime_tensors` execute."""
    tensors = [t for t in (runtime_tensors or ()) if isinstance(t, torch.Tensor)]
    if tensors:
        if any(t.device.type == "cuda" for t in tensors) and torch.cuda.is_available():
            idx = next((t.device.index or 0) for t in tensors if t.device.type == "cuda")
            return f"cuda:{torch.cuda.get_device_name(idx).strip()}"
        if any(t.device.type == "mps" for t in tensors) and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "apple_mps"
        mach = (platform.machine() or "generic").strip().lower()
        return f"host_cpu_{mach}"
    return detect_available_host_device()


def get_silicon_contract(target: Optional[str]) -> SiliconPrecisionContract:
    if not target:
        return detect_local_cuda_silicon_contract()
    raw = target.strip()
    key = raw.lower()
    if key in ("cpu", "host_cpu"):
        return _make_host_cpu_contract()
    if key.startswith("host_cpu_"):
        if key not in SILICON_CONTRACTS:
            SILICON_CONTRACTS[key] = _make_host_cpu_contract(key)
        return SILICON_CONTRACTS[key]
    if key.startswith("cuda:"):
        return detect_local_cuda_silicon_contract()
    resolved = _ALIASES.get(key, key)
    if resolved not in SILICON_CONTRACTS:
        raise KeyError(f"Unknown silicon target {target!r}; valid: {sorted(SILICON_CONTRACTS)}")
    return SILICON_CONTRACTS[resolved]


def detect_local_cuda_silicon_contract(runtime_tensors: Optional[Sequence[Any]] = None) -> SiliconPrecisionContract:
    """Auto-detect active local silicon contract without ever fabricating an absent Hopper/Blackwell GPU."""
    exec_dev = detect_executed_device(runtime_tensors)
    if not exec_dev.startswith("cuda:") or not torch.cuda.is_available():
        return get_silicon_contract(exec_dev)
    if hasattr(torch.version, "hip") and torch.version.hip:
        return SILICON_CONTRACTS["amd_gfx942_mi300x"]
    major, minor = torch.cuda.get_device_capability(0)
    cc = major * 10 + minor
    if cc >= 100:
        return SILICON_CONTRACTS["nvidia_sm100_blackwell"]
    if cc >= 90:
        return SILICON_CONTRACTS["nvidia_sm90_hopper"]
    if cc == 89:
        return SILICON_CONTRACTS["nvidia_sm89_ada"]
    return SILICON_CONTRACTS["nvidia_sm80_ampere"]


def is_target_silicon_physically_present(
    target_contract: SiliconPrecisionContract,
    executed_device: str,
) -> bool:
    """Return True strictly when `executed_device` physically matches `target_contract`."""
    sid = target_contract.silicon_id
    if sid.startswith("host_cpu_"):
        return executed_device.startswith("host_cpu_")
    if sid == "apple_mps":
        return executed_device == "apple_mps"
    if sid == "amd_gfx942_mi300x":
        return (
            executed_device.startswith("cuda:")
            and bool(getattr(torch.version, "hip", None))
            and ("mi300" in executed_device.lower() or "gfx942" in executed_device.lower())
        )
    if sid.startswith("nvidia_sm"):
        if not (executed_device.startswith("cuda:") and torch.cuda.is_available() and not getattr(torch.version, "hip", None)):
            return False
        major, minor = torch.cuda.get_device_capability(0)
        cc = major * 10 + minor
        if sid == "nvidia_sm100_blackwell":
            return cc >= 100
        if sid == "nvidia_sm90_hopper":
            return 90 <= cc < 100
        if sid == "nvidia_sm89_ada":
            return cc == 89
        if sid == "nvidia_sm80_ampere":
            return 80 <= cc < 89
        return False
    if sid == "aws_trn1_trn2_neuron":
        return executed_device.startswith("neuron") or executed_device.startswith("xla")
    return False


def resolve_hardware_provenance(
    silicon_target: Optional[str],
    runtime_tensors: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Compute honest physical execution device vs. target silicon contract provenance."""
    executed_device = detect_executed_device(runtime_tensors)
    if silicon_target:
        target_contract = get_silicon_contract(silicon_target)
    else:
        target_contract = detect_local_cuda_silicon_contract(runtime_tensors)
    live_verified = is_target_silicon_physically_present(target_contract, executed_device)
    effective_silicon_id = target_contract.silicon_id if live_verified else executed_device
    if not live_verified:
        ref_prov = "Host-CPU Exact FP64 Contract Simulation (target accelerator not physically present)"
    elif executed_device.startswith("host_cpu_"):
        ref_prov = "Local Host-CPU Exact FP64 Reference"
    elif target_contract.requires_host_cpu_fp64_bridge:
        ref_prov = f"{target_contract.display_name} Candidate vs. Host-CPU Exact FP64 Reference"
    else:
        ref_prov = "On-Device Exact FP64 Reference"
    return {
        "executed_device": executed_device,
        "target_contract": target_contract,
        "target_silicon_contract": target_contract.silicon_id,
        "live_target_hardware_verified": bool(live_verified),
        "effective_silicon_id": effective_silicon_id,
        "reference_provenance": ref_prov,
    }


def parameterize_num_warps(threads_per_cta: int, silicon_id: str) -> int:
    """Compute hardware `num_warps` for a target thread-block count across 32-lane warps vs 64-lane wavefronts."""
    contract = get_silicon_contract(silicon_id)
    w = contract.warp_or_wavefront_width
    return max(1, min(16, (threads_per_cta + w - 1) // w))


def canonicalize_and_quantize_fp8(x: torch.Tensor, silicon_id: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform silicon-accurate rowwise dynamic FP8 scale-quantize-dequantize respecting E4M3FN vs E4M3FNUZ."""
    contract = get_silicon_contract(silicon_id)
    xf = x.to(torch.float32)
    # Canonicalize -0.0 -> +0.0 before FNUZ conversion so sign bit never produces 0x80 NaN!
    if contract.fp8_hex_0x80_is_nan:
        xf = torch.where(xf == 0.0, torch.zeros_like(xf), xf)
    max_val = contract.fp8_max_representable
    amax = torch.amax(torch.abs(xf), dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / max_val, torch.ones_like(amax))
    scaled = torch.clamp(xf / scale, -max_val, max_val)
    if contract.fp8_hex_0x80_is_nan:
        scaled = torch.where(scaled == 0.0, torch.zeros_like(scaled), scaled)
        fp8_dt = getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
    else:
        fp8_dt = torch.float8_e4m3fn
    q_fp8 = scaled.to(fp8_dt)
    if contract.fp8_hex_0x80_is_nan:
        # Verify zero 0x80 NaN bytes emitted after canonicalization
        raw_u8 = q_fp8.view(torch.uint8)
        if bool((raw_u8 == 0x80).any()):
            raw_u8 = torch.where(raw_u8 == 0x80, torch.zeros_like(raw_u8), raw_u8)
            q_fp8 = raw_u8.view(fp8_dt)
    deq = q_fp8.to(torch.float32) * scale
    return deq.to(x.dtype), scale
