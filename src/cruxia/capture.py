"""Automated PyTorch Subgraph Capture, Differential Qualification & Local Compilation (`cruxia.capture`).

Extracts `TorchDynamo` + `AOTAutograd` (`aot_module_simplified`) forward+backward subgraphs from
arbitrary `torch.nn.Module` models while cleanly isolating:
  - Dynamic data-dependent Python control flow (`Tensor.item()`, data-dependent branches)
  - Custom `torch.autograd.Function` / opaque C++ extensions
  - Distributed collectives (`torch.distributed.all_reduce`, `all_gather`, `reduce_scatter`, `_c10d_functional`)
  - Runtime/autograd crashes (e.g. in-place mutation corrupting saved backward tensors)
without ever crashing with an unhandled traceback, stamping every break, fallback, or failed gate honestly
in an Ed25519-signed `.crux` v2 receipt with accurate physical hardware provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any, Callable, Optional, Sequence

import functorch.compile
import torch
import torch.nn as nn
from torch._functorch.aot_autograd import aot_module_simplified
from torch.utils._python_dispatch import TorchDispatchMode

from .firewall import sanitize_workspace_paths, scrub_secrets
from .oracle import (
    _FP8_DTYPES,
    ALLOWED_DTYPE_SET,
    ArgSpec,
    CruxiaDifferentialOracle,
    SubgraphContract,
)
from .precision import resolve_hardware_provenance
from .receipts import FragmentCoverageEntry, build_module_coverage_receipt
from .synthesizer import LocalVerifiedSynthesizer, emit_local_compiled_artifact


_COLLECTIVE_KEYWORDS: tuple[str, ...] = (
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "broadcast",
    "_c10d_functional",
    "torch.distributed",
    "ProcessGroup",
    "wait_tensor",
)


def _classify_break_reason(reason_str: str) -> tuple[str, str]:
    clean = scrub_secrets(sanitize_workspace_paths(str(reason_str))).strip()
    low = clean.lower()
    if any(k.lower() in low for k in _COLLECTIVE_KEYWORDS):
        return "DISTRIBUTED_COLLECTIVE_BOUNDARY", f"Distributed collective boundary isolated: {clean[:220]}"
    if "autograd.function" in low or "custom function" in low:
        return "CUSTOM_AUTOGRAD_BOUNDARY", f"Custom autograd boundary isolated: {clean[:220]}"
    if ".item()" in low or "data-dependent" in low or "Dynamic" in clean or "jump" in low or "if " in low:
        return "DYNAMIC_CONTROL_FLOW_BREAK", f"Dynamic data-dependent control-flow break isolated: {clean[:220]}"
    return "GRAPH_BREAK_EAGER", f"TorchDynamo eager graph break isolated: {clean[:220]}"


class _ATenSignatureProbeMode(TorchDispatchMode):
    """Lightweight ATen dispatch probe detecting attention (`SDPA` / `matmul+softmax`) and `FP8` casts."""

    def __init__(self) -> None:
        super().__init__()
        self.saw_sdpa: bool = False
        self.saw_matmul: bool = False
        self.saw_softmax: bool = False
        self.saw_fp8: bool = False

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
    ) -> Any:
        fname = str(getattr(func, "__name__", func)).lower()
        if "scaled_dot_product" in fname or "sdpa" in fname:
            self.saw_sdpa = True
        if any(k in fname for k in ("matmul", "bmm", "mm", "addmm")):
            self.saw_matmul = True
        if "softmax" in fname:
            self.saw_softmax = True
        kw = kwargs or {}
        if kw.get("dtype") in _FP8_DTYPES or any((a in _FP8_DTYPES) for a in args if isinstance(a, torch.dtype)):
            self.saw_fp8 = True
        out = func(*args, **kw)
        if isinstance(out, torch.Tensor) and out.dtype in _FP8_DTYPES:
            self.saw_fp8 = True
        return out


def _probe_callable_op_profile(
    fn_or_mod: Callable[..., Any],
    tensor_args: Sequence[Any],
) -> tuple[bool, bool]:
    """Return `(is_attention_qkv, uses_fp8)` by probing `fn_or_mod` once on detached clones."""
    probe = _ATenSignatureProbeMode()
    try:
        cloned = [a.detach().clone() if isinstance(a, torch.Tensor) else a for a in tensor_args]
        with torch.no_grad(), probe:
            _ = fn_or_mod(*cloned)
    except Exception:
        pass
    is_attn = probe.saw_sdpa or (probe.saw_matmul and probe.saw_softmax)
    return is_attn, probe.saw_fp8


def _is_binary_01_int_mask(val: torch.Tensor) -> bool:
    if val.dtype not in (torch.int32, torch.int64) or val.numel() == 0 or val.ndim < 2:
        return False
    try:
        vmin = int(val.min().item())
        vmax = int(val.max().item())
        return vmin >= 0 and vmax <= 1
    except Exception:
        return False


def _probe_odd_shapes_for_module(
    ref_mod: Callable[..., Any],
    example_args: Sequence[Any],
    tensor_indices: Sequence[int],
) -> dict[int, tuple[int, ...]]:
    """Synthesize genuine odd / non-power-of-2 shapes accepted by `ref_mod` (catching tail-truncation bugs like `B08`)."""
    param_dims: set[int] = set()
    if isinstance(ref_mod, nn.Module):
        for p in ref_mod.parameters():
            param_dims.update(int(d) for d in p.shape)
        for b in ref_mod.buffers():
            param_dims.update(int(d) for d in b.shape)

    def _perturb_dim(d: int) -> int:
        if d <= 1 or d in param_dims:
            return d
        if d == 2:
            return 3
        if d % 2 == 0:
            return d - 1
        if d % 16 == 0:
            return d - 1
        return d

    base_shapes = {idx: tuple(int(d) for d in example_args[idx].shape) for idx in tensor_indices}

    # Candidate 1: Perturb all non-parameter axes on <=3D tensors; batch & sequence axes on >=4D tensors
    cand1: dict[int, tuple[int, ...]] = {}
    for idx in tensor_indices:
        shp = base_shapes[idx]
        nd = len(shp)
        if nd == 0:
            cand1[idx] = shp
        elif nd <= 3:
            cand1[idx] = tuple(_perturb_dim(d) for d in shp)
        else:
            # Keep head axis (1) and head_dim (-1) intact for GQA / RoPE compatibility, perturb batch & sequence axes
            cand1[idx] = tuple(
                (_perturb_dim(d) if (ax == 0 or 2 <= ax < nd - 1) else d)
                for ax, d in enumerate(shp)
            )

    # Candidate 2: Perturb only leading batch/outer dimension
    cand2: dict[int, tuple[int, ...]] = {}
    for idx in tensor_indices:
        shp = base_shapes[idx]
        if len(shp) >= 2 and shp[0] > 1:
            cand2[idx] = (_perturb_dim(shp[0]),) + shp[1:]
        else:
            cand2[idx] = shp

    for cand in (cand1, cand2):
        if cand == base_shapes:
            continue
        try:
            probe_full = list(example_args)
            g = torch.Generator(device="cpu").manual_seed(20202)
            for idx in tensor_indices:
                orig: torch.Tensor = example_args[idx]
                shp = cand[idx]
                if orig.dtype == torch.bool:
                    pt = (torch.rand(shp, generator=g) > 0.3).to(device=orig.device)
                elif not orig.is_floating_point():
                    hi = 2 if _is_binary_01_int_mask(orig) else max(2, int(orig.max().item()) + 1 if orig.numel() > 0 else 16)
                    pt = torch.randint(0, hi, shp, generator=g, dtype=torch.int64).to(device=orig.device, dtype=orig.dtype)
                else:
                    pt = (torch.randn(shp, generator=g, dtype=torch.float32) * 0.5).to(device=orig.device, dtype=orig.dtype)
                probe_full[idx] = pt
            with torch.no_grad():
                out = ref_mod(*probe_full)
            first = out[0] if isinstance(out, (tuple, list)) and out else out
            if isinstance(first, torch.Tensor):
                return cand
        except Exception:
            continue

    return base_shapes


def _infer_contract_from_inputs(
    op_id: str,
    fn_or_gm: Callable[..., Any],
    example_inputs: Sequence[Any],
    *,
    enable_odd_shape_probe: bool = False,
) -> tuple[SubgraphContract, list[int]]:
    """Build an accurate `SubgraphContract` from `example_inputs` and ATen operator profile."""
    tensor_indices: list[int] = [i for i, v in enumerate(example_inputs) if isinstance(v, torch.Tensor)]
    arg_specs: list[ArgSpec] = []
    io_bytes = 0
    precision_tier = "fp32"

    placeholders = (
        [n for n in fn_or_gm.graph.nodes if n.op == "placeholder"]
        if isinstance(fn_or_gm, torch.fx.GraphModule)
        else []
    )
    is_attn, uses_fp8 = _probe_callable_op_profile(fn_or_gm, example_inputs)
    if isinstance(fn_or_gm, torch.fx.GraphModule):
        code_low = fn_or_gm.code.lower()
        if "scaled_dot_product_attention" in code_low or (("matmul" in code_low or "bmm" in code_low) and "softmax" in code_low):
            is_attn = True
        if "float8_" in code_low:
            uses_fp8 = True

    odd_shapes_map = (
        _probe_odd_shapes_for_module(fn_or_gm, example_inputs, tensor_indices)
        if enable_odd_shape_probe
        else {idx: tuple(int(d) for d in example_inputs[idx].shape) for idx in tensor_indices}
    )

    for idx in tensor_indices:
        val: torch.Tensor = example_inputs[idx]
        ph_name = str(placeholders[idx].name).lower() if idx < len(placeholders) else ""
        is_param = (
            isinstance(val, nn.Parameter)
            or ("parameter" in ph_name)
            or ("weight" in ph_name)
            or ("bias" in ph_name)
        )
        shp = tuple(int(d) for d in val.shape)
        odd_shp = odd_shapes_map.get(idx, shp)
        dt_str = str(val.dtype).replace("torch.", "")
        if val.dtype == torch.bfloat16 and precision_tier == "fp32":
            precision_tier = "bf16"
        elif val.dtype == torch.float16 and precision_tier == "fp32":
            precision_tier = "fp16"
        elif "float8" in dt_str:
            precision_tier = "fp8"

        elem_size = val.element_size() if val.dtype in ALLOWED_DTYPE_SET else 4
        io_bytes += max(1, val.numel()) * elem_size * (3 if val.requires_grad else 1)

        vocab_classes = 128
        if not val.is_floating_point():
            if val.dtype == torch.bool:
                kind = "bool_mask"
                vocab_classes = 2
            elif _is_binary_01_int_mask(val):
                kind = "mask_01"
                vocab_classes = 2
            else:
                kind = "index_ids"
                if val.numel() > 0:
                    try:
                        max_id = int(val.max().item())
                        min_id = int(val.min().item())
                        if min_id < 0:
                            kind = "target_ids_with_ignore"
                        vocab_classes = max(2, max_id + 2)
                    except Exception:
                        vocab_classes = 128
        elif is_param:
            if "bias" in ph_name:
                kind = "bias"
            elif val.ndim >= 2:
                kind = "matrix_weight"
            else:
                kind = "weight_1d"
        elif is_attn and val.ndim >= 3 and (val.requires_grad or val.ndim >= 4 and val.shape[0] > 1):
            kind = "qkv"
        elif val.ndim == 1:
            kind = "weight_1d" if val.requires_grad else "bias"
        else:
            kind = "activation"

        arg_specs.append(
            ArgSpec(
                name=f"in_{len(arg_specs)}",
                prod_shape=shp,
                test_shape=shp,
                odd_shape=odd_shp,
                dtype=dt_str,
                kind=kind,
                requires_grad=bool(val.requires_grad and val.is_floating_point()),
                vocab_or_num_classes=vocab_classes,
            )
        )

    if uses_fp8:
        precision_tier = "fp8"

    if isinstance(fn_or_gm, torch.fx.GraphModule):
        op_names = [n.name for n in fn_or_gm.graph.nodes if n.op in ("call_function", "call_method", "call_module")]
        title = f"{op_id}: " + (", ".join(op_names[:6]) + ("..." if len(op_names) > 6 else ""))
        stratum = "captured_fx_fragment"
    else:
        title = f"{op_id}: {type(fn_or_gm).__name__}"
        stratum = "module_differential_gate"

    contract = SubgraphContract(
        op_id=op_id,
        title=title,
        precision_tier=precision_tier,
        approx_io_bytes_prod=max(64, io_bytes),
        args=tuple(arg_specs),
        stratum=stratum,
    )
    return contract, tensor_indices


@dataclass
class CapturedFragmentRecord:
    fragment_id: str
    fx_code: str
    fx_node_count: int
    op_names: list[str]
    contract: SubgraphContract
    aot_fwd_graph: Optional[str] = None
    aot_bwd_graph: Optional[str] = None
    runtime_timings_ms: list[float] = field(default_factory=list)
    oracle_audit: Optional[dict[str, Any]] = None
    compiled_override_fn: Optional[Callable[..., Any]] = None
    compiled_kernel_sha256: str = ""
    local_passes_applied: list[str] = field(default_factory=list)
    synthesized_source: str = ""

    @property
    def median_runtime_ms(self) -> float:
        if not self.runtime_timings_ms:
            return 0.0
        s = sorted(self.runtime_timings_ms)
        return float(s[len(s) // 2])


@dataclass
class CapturedModulePlan:
    module_name: str
    silicon_id: str
    captured_fragments: list[CapturedFragmentRecord]
    break_reasons: list[tuple[str, str]]
    total_module_runtime_ms: float
    receipt: dict[str, Any]
    module_oracle_audit: Optional[dict[str, Any]] = None


def _measure_single_call_ms(fn: Callable[[], Any], is_cuda: bool) -> tuple[Any, float]:
    if is_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        out = fn()
        ev_e.record()
        torch.cuda.synchronize()
        return out, float(ev_s.elapsed_time(ev_e))
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def _wrap_callable_on_tensor_positions(
    fn_or_mod: Callable[..., Any],
    fixed_template: Sequence[Any],
    tensor_positions: Sequence[int],
) -> Callable[..., Any]:
    def _wrapped(*t_args: torch.Tensor) -> Any:
        full = list(fixed_template)
        for pos, tv in zip(tensor_positions, t_args):
            full[pos] = tv
        out = fn_or_mod(*full)
        return out[0] if isinstance(out, (tuple, list)) and len(out) == 1 else out

    return _wrapped


def capture_and_qualify_module(
    module: nn.Module,
    example_args: Sequence[Any],
    *,
    reference_module: Optional[Callable[..., Any]] = None,
    silicon_target: Optional[str] = None,
    candidate_fragment_overrides: Optional[dict[str, tuple[Callable[..., Any], str]]] = None,
    compile_locally: bool = False,
    out_dir: Optional[Path | str] = None,
    cli_command: Optional[str] = None,
    verify_fragments_12gate: bool = True,
    timing_iters: int = 5,
    telemetry_enabled: bool = False,
    signing_key_path: Optional[Path | str] = None,
) -> CapturedModulePlan:
    """Capture `TorchDynamo` + `aot_module_simplified` forward+backward fragments on `module`,
    verify module-level and fragment-level 12-gate `FP64` equivalence (against `reference_module`
    if provided, plus intrinsic stride/canary/autograd/boundary checks), optionally compile verified
    fragments locally (`compile_locally=True`), and emit an Ed25519-signed `.crux` v2 receipt.
    """
    is_cuda = any(isinstance(a, torch.Tensor) and a.is_cuda for a in example_args)
    device_str = (
        str(next(a.device for a in example_args if isinstance(a, torch.Tensor)))
        if any(isinstance(a, torch.Tensor) for a in example_args)
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    hw = resolve_hardware_provenance(silicon_target, example_args)
    executed_device: str = hw["executed_device"]
    target_silicon_contract: str = hw["target_silicon_contract"]
    live_target_hardware_verified: bool = hw["live_target_hardware_verified"]
    effective_silicon_id: str = hw["effective_silicon_id"]

    mode_str = "compile" if (compile_locally or bool(candidate_fragment_overrides)) else "qualify"
    effective_cli_cmd = cli_command or mode_str
    mod_name = getattr(module, "expr", None)
    module_display_name = f"DeclarativeOp({mod_name})" if isinstance(mod_name, str) else type(module).__name__

    # Check upfront for unsupported dtypes on module inputs (fail-closed, never crash or false-clean)
    unsupported_in = [
        (i, a.dtype) for i, a in enumerate(example_args) if isinstance(a, torch.Tensor) and a.dtype not in ALLOWED_DTYPE_SET
    ]
    if unsupported_in:
        idx0, bad_dt = unsupported_in[0]
        entry = FragmentCoverageEntry(
            fragment_id="frag_00_input_dtype_gate",
            fragment_kind="COMPILABLE_SUBGRAPH",
            verification_status="UNSUPPORTED_DTYPE",
            gates_passed=0,
            gates_total=12,
            runtime_ms=0.0,
            op_summary=module_display_name,
            silicon_id=effective_silicon_id,
            reference_provenance="Fail-Closed Input Dtype Gate",
            fallback_or_break_reason=f"UNSUPPORTED_DTYPE on arg[{idx0}]: {bad_dt}",
        )
        rec = build_module_coverage_receipt(
            module_name=module_display_name,
            mode=mode_str,
            cli_command=effective_cli_cmd,
            silicon_id=effective_silicon_id,
            executed_device=executed_device,
            target_silicon_contract=target_silicon_contract,
            live_target_hardware_verified=live_target_hardware_verified,
            fragments=[entry],
            total_module_runtime_ms=0.0,
            telemetry_enabled=telemetry_enabled,
            signing_key_path=signing_key_path,
        )
        return CapturedModulePlan(
            module_name=module_display_name,
            silicon_id=effective_silicon_id,
            captured_fragments=[],
            break_reasons=[("UNSUPPORTED_DTYPE", f"arg[{idx0}] has unsupported dtype {bad_dt}")],
            total_module_runtime_ms=0.0,
            receipt=rec,
        )

    oracle = CruxiaDifferentialOracle(device=device_str, silicon_target=target_silicon_contract)

    # 1. Module-level 12-gate differential verification (against explicit `--reference` OR intrinsic self-FP64)
    #    Running before TorchDynamo specialization guarantees non-contiguous stride checks (`G03`),
    #    canary/in-place mutation checks (`G04`), autograd directional sensitivity (`G01`), odd-tail shapes (`G02`),
    #    and masked NaN padding (`G07`) test the full Python `module.forward` without Dynamo specialization!
    ref_target = reference_module if reference_module is not None else module
    module_contract, mod_tensor_positions = _infer_contract_from_inputs(
        "module_root",
        ref_target,
        example_args,
        enable_odd_shape_probe=True,
    )
    module_oracle_audit: Optional[dict[str, Any]] = None
    if verify_fragments_12gate and len(module_contract.args) > 0:
        ref_mod_fn = (
            ref_target
            if (isinstance(ref_target, nn.Module) and len(mod_tensor_positions) == len(example_args))
            else _wrap_callable_on_tensor_positions(ref_target, example_args, mod_tensor_positions)
        )
        cand_mod_fn = _wrap_callable_on_tensor_positions(module, example_args, mod_tensor_positions)
        module_oracle_audit = oracle.run_all_12_gates(ref_mod_fn, cand_mod_fn, module_contract)

    # 2. Inspect graph breaks cleanly with `torch._dynamo.explain` (wrapped safely so collective/custom ops never crash)
    torch._dynamo.reset()
    classified_breaks: list[tuple[str, str]] = []
    try:
        exp_args = [
            a.detach().clone().requires_grad_(a.requires_grad) if isinstance(a, torch.Tensor) else a
            for a in example_args
        ]
        explanation = torch._dynamo.explain(module)(*exp_args)
        for br in getattr(explanation, "break_reasons", []) or []:
            reason_txt = getattr(br, "reason", str(br))
            classified_breaks.append(_classify_break_reason(reason_txt))
    except Exception as exc:
        classified_breaks.append(_classify_break_reason(f"{type(exc).__name__}: {exc}"))

    # 3. Custom TorchDynamo + AOTAutograd (`aot_module_simplified`) fragment extractor, local synthesizer & timer
    torch._dynamo.reset()
    captured_records: list[CapturedFragmentRecord] = []
    overrides = candidate_fragment_overrides or {}
    raw_cache_dir = out_dir if out_dir is not None else os.environ.get("CRUXIA_CACHE_DIR", ".cruxia_cache")
    local_synth = LocalVerifiedSynthesizer(raw_cache_dir) if compile_locally else None
    timing_enabled = False

    def _cruxia_dynamo_backend(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
        frag_idx = len(captured_records)
        frag_id = f"frag_{frag_idx:02d}"
        contract, tensor_positions = _infer_contract_from_inputs(
            frag_id,
            gm,
            example_inputs,
            enable_odd_shape_probe=False,
        )
        op_names = [
            str(n.target if isinstance(n.target, str) else getattr(n.target, "__name__", n.name))
            for n in gm.graph.nodes
            if n.op in ("call_function", "call_method", "call_module")
        ]
        rec = CapturedFragmentRecord(
            fragment_id=frag_id,
            fx_code=scrub_secrets(sanitize_workspace_paths(gm.code.strip())),
            fx_node_count=len(list(gm.graph.nodes)),
            op_names=op_names,
            contract=contract,
        )

        active_gm: torch.fx.GraphModule = gm
        if frag_id in overrides:
            ov_fn, ov_sha = overrides[frag_id]
            rec.compiled_override_fn = ov_fn
            rec.compiled_kernel_sha256 = ov_sha
        elif local_synth is not None:
            try:
                opt_gm, passes, frag_src, frag_sha = local_synth.synthesize_fragment(
                    frag_id=frag_id,
                    gm=gm,
                    silicon_target=target_silicon_contract,
                )
                active_gm = opt_gm
                rec.local_passes_applied = passes
                rec.synthesized_source = frag_src
                rec.compiled_kernel_sha256 = frag_sha
            except Exception:
                active_gm = gm
                rec.compiled_kernel_sha256 = ""

        if verify_fragments_12gate and len(contract.args) > 0:
            fixed_template = list(example_inputs)
            ref_frag_callable = _wrap_callable_on_tensor_positions(gm, fixed_template, tensor_positions)
            if rec.compiled_override_fn is not None:
                cand_callable = rec.compiled_override_fn
            elif active_gm is not gm:
                cand_callable = _wrap_callable_on_tensor_positions(active_gm, fixed_template, tensor_positions)
            else:
                cand_callable = ref_frag_callable

            audit_res = oracle.run_all_12_gates(ref_frag_callable, cand_callable, contract)
            rec.oracle_audit = audit_res
            if not audit_res.get("all_12_passed"):
                # Fail-closed fallback: reject unverified override/rewrite and fall back to eager!
                rec.compiled_override_fn = None
                rec.compiled_kernel_sha256 = ""
                active_gm = gm
                if local_synth is not None:
                    fail_msg = "; ".join(f"{k}: {v}" for k, v in (audit_res.get("failed_gates") or {}).items())
                    local_synth.cache.record_retracted_cliff(
                        op_id=f"{module_display_name}_{frag_id}",
                        silicon_id=effective_silicon_id,
                        family="CruxiaLocalFX",
                        model_slug="local/cruxia-fx-inductor-wrapper",
                        reason=fail_msg or "Failed 12-gate verification",
                    )

        captured_records.append(rec)

        def _fw_compiler(fw_gm: torch.fx.GraphModule, _fw_in: list[Any]) -> Callable[..., Any]:
            rec.aot_fwd_graph = str(fw_gm.graph)

            def _unboxed_fw(*run_args: Any) -> Any:
                if not timing_enabled:
                    return fw_gm.forward(*run_args)
                out, dt_ms = _measure_single_call_ms(
                    lambda: fw_gm.forward(*run_args),
                    is_cuda=is_cuda,
                )
                rec.runtime_timings_ms.append(dt_ms)
                return out

            return functorch.compile.make_boxed_func(_unboxed_fw)

        def _bw_compiler(bw_gm: torch.fx.GraphModule, _bw_in: list[Any]) -> Callable[..., Any]:
            rec.aot_bwd_graph = str(bw_gm.graph)

            def _unboxed_bw(*run_args: Any) -> Any:
                if not timing_enabled:
                    return bw_gm.forward(*run_args)
                out, dt_ms = _measure_single_call_ms(
                    lambda: bw_gm.forward(*run_args),
                    is_cuda=is_cuda,
                )
                if rec.runtime_timings_ms:
                    rec.runtime_timings_ms[-1] += dt_ms
                else:
                    rec.runtime_timings_ms.append(dt_ms)
                return out

            return functorch.compile.make_boxed_func(_unboxed_bw)

        if rec.compiled_override_fn is not None and len(tensor_positions) == len(example_inputs):
            ov_active = rec.compiled_override_fn

            def _run_verified_override(*run_args: Any) -> Any:
                if not timing_enabled:
                    res = ov_active(*run_args)
                    return (res,) if isinstance(gm(*run_args), tuple) and not isinstance(res, tuple) else res
                res, dt_ms = _measure_single_call_ms(lambda: ov_active(*run_args), is_cuda=is_cuda)
                rec.runtime_timings_ms.append(dt_ms)
                return res

            return _run_verified_override

        try:
            return aot_module_simplified(active_gm, example_inputs, fw_compiler=_fw_compiler, bw_compiler=_bw_compiler)
        except Exception:
            rec.compiled_kernel_sha256 = ""
            rec.oracle_audit = {
                "verdict": "UNVERIFIED_EAGER",
                "all_12_passed": False,
                "gates_passed": 0,
                "failed_gates": {"AOT_CAPTURE": "Fell back to eager execution during AOTAutograd"},
            }
            return gm.forward

    compiled_mod = torch.compile(module, backend=_cruxia_dynamo_backend, fullgraph=False)

    def _run_step() -> None:
        step_args = [
            a.detach().clone().requires_grad_(a.requires_grad) if isinstance(a, torch.Tensor) else a
            for a in example_args
        ]
        out = compiled_mod(*step_args)
        first_t = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(first_t, torch.Tensor) and first_t.is_floating_point() and first_t.requires_grad:
            first_t.sum().backward()

    # Warmup capture + AOT compilation (NEVER crash on buggy user modules!)
    runtime_crash_reason = ""
    total_med_ms = 0.0
    try:
        _run_step()
        timing_enabled = True
        total_step_times: list[float] = []
        for _ in range(max(1, timing_iters)):
            _, step_ms = _measure_single_call_ms(_run_step, is_cuda=is_cuda)
            total_step_times.append(step_ms)
        timing_enabled = False
        total_sorted = sorted(total_step_times)
        total_med_ms = float(total_sorted[len(total_sorted) // 2])
    except Exception as exc:
        timing_enabled = False
        runtime_crash_reason = scrub_secrets(sanitize_workspace_paths(f"{type(exc).__name__}: {exc}"))[:260]

    mod_failed = bool(module_oracle_audit is not None and not module_oracle_audit.get("all_12_passed"))
    mod_fail_str = ""
    mod_fwd_err = 0.0
    mod_bwd_err = 0.0
    if mod_failed and module_oracle_audit is not None:
        mod_fail_str = "; ".join(
            f"{k}: {v}" for k, v in (module_oracle_audit.get("failed_gates") or {}).items()
        )[:260]
        mg_det = module_oracle_audit.get("gate_details") or {}
        mod_fwd_err = max((float(v.get("fwd_max_err", 0.0)) for v in mg_det.values() if isinstance(v, dict)), default=0.0)
        mod_bwd_err = max((float(v.get("bwd_max_err", 0.0)) for v in mg_det.values() if isinstance(v, dict)), default=0.0)

    # Build fragment coverage entries (enforcing fail-closed downgrade if module-level 12-gate check or runtime step failed!)
    coverage_entries: list[FragmentCoverageEntry] = []
    verified_compiled_fragments: list[tuple[str, str, list[str], str]] = []
    sum_captured_ms = 0.0

    for rec in captured_records:
        f_ms = rec.median_runtime_ms
        sum_captured_ms += f_ms
        aud = rec.oracle_audit or {}
        frag_passed = bool(aud.get("all_12_passed")) and (not mod_failed) and (not runtime_crash_reason)

        if frag_passed:
            verdict = "VERIFIED_12_OF_12"
            gates_passed = 12
        else:
            raw_v = str(aud.get("verdict") or "")
            if (
                raw_v == "UNSUPPORTED_DTYPE"
                or (module_oracle_audit and module_oracle_audit.get("verdict") == "UNSUPPORTED_DTYPE")
            ):
                verdict = "UNSUPPORTED_DTYPE"
            elif raw_v == "INCONCLUSIVE_TIMEOUT":
                verdict = "INCONCLUSIVE_TIMEOUT"
            else:
                verdict = "VERIFICATION_FAILED" if (mod_failed or runtime_crash_reason or not aud.get("all_12_passed", True)) else "UNVERIFIED_EAGER"
            if mod_failed and module_oracle_audit is not None:
                gates_passed = min(int(aud.get("gates_passed", 12)), int(module_oracle_audit.get("gates_passed", 0)))
            elif runtime_crash_reason:
                gates_passed = 0
            else:
                gates_passed = int(aud.get("gates_passed", 0))
            rec.compiled_kernel_sha256 = ""

        g_det = aud.get("gate_details") or {}
        fwd_err = max(
            mod_fwd_err,
            max((float(v.get("fwd_max_err", 0.0)) for v in g_det.values() if isinstance(v, dict)), default=0.0),
        )
        bwd_err = max(
            mod_bwd_err,
            max((float(v.get("bwd_max_err", 0.0)) for v in g_det.values() if isinstance(v, dict)), default=0.0),
        )
        frag_fail_str = "; ".join(f"{k}: {v}" for k, v in (aud.get("failed_gates") or {}).items())[:260]
        combined_reason = mod_fail_str or frag_fail_str or runtime_crash_reason

        if frag_passed and local_synth is not None and rec.compiled_kernel_sha256:
            local_synth.cache.record_verified_kernel(
                op_id=f"{module_display_name}_{rec.fragment_id}",
                silicon_id=effective_silicon_id,
                family="CruxiaLocalFX",
                model_slug="local/cruxia-fx-inductor-wrapper",
                code=rec.synthesized_source,
                median_ms=f_ms,
            )
            verified_compiled_fragments.append(
                (rec.fragment_id, rec.compiled_kernel_sha256, rec.local_passes_applied, rec.synthesized_source)
            )
        elif local_synth is not None and (mod_failed or runtime_crash_reason):
            local_synth.cache.record_retracted_cliff(
                op_id=f"{module_display_name}_{rec.fragment_id}",
                silicon_id=effective_silicon_id,
                family="CruxiaLocalFX",
                model_slug="local/cruxia-fx-inductor-wrapper",
                reason=combined_reason or "Module-level 12-gate failure",
            )

        coverage_entries.append(
            FragmentCoverageEntry(
                fragment_id=rec.fragment_id,
                fragment_kind="COMPILABLE_SUBGRAPH",
                verification_status=verdict,
                gates_passed=gates_passed,
                gates_total=12,
                runtime_ms=round(f_ms, 5),
                op_summary=", ".join(rec.op_names[:8]),
                silicon_id=effective_silicon_id,
                reference_provenance=str(
                    aud.get("reference_provenance")
                    or (module_oracle_audit or {}).get("reference_provenance")
                    or oracle.ref_backend.provenance_tag
                ),
                fallback_or_break_reason=combined_reason,
                fwd_max_err_vs_fp64=fwd_err,
                bwd_max_err_vs_fp64=bwd_err,
                compiled_kernel_sha256=rec.compiled_kernel_sha256 if frag_passed else "",
            )
        )

    # Distribute residual uncaptured runtime across isolated graph breaks (never hiding breaks!)
    residual_eager_ms = max(0.0, total_med_ms - sum_captured_ms)
    if classified_breaks:
        per_break_ms = residual_eager_ms / len(classified_breaks)
        for b_idx, (b_kind, b_reason) in enumerate(classified_breaks):
            full_b_reason = f"{b_reason} | {mod_fail_str}"[:260] if mod_fail_str else b_reason
            coverage_entries.append(
                FragmentCoverageEntry(
                    fragment_id=f"break_{b_idx:02d}",
                    fragment_kind=b_kind,
                    verification_status="VERIFICATION_FAILED" if (mod_failed or runtime_crash_reason) else "UNVERIFIED_EAGER",
                    gates_passed=0,
                    gates_total=12,
                    runtime_ms=round(max(0.0001, per_break_ms), 5),
                    op_summary=b_kind,
                    silicon_id=effective_silicon_id,
                    reference_provenance="Uncaptured Eager Graph Break",
                    fallback_or_break_reason=full_b_reason,
                )
            )
    elif not captured_records:
        fallback_reason = mod_fail_str or runtime_crash_reason or "Zero TorchDynamo FX graphs captured"
        coverage_entries.append(
            FragmentCoverageEntry(
                fragment_id="break_00_full_eager",
                fragment_kind="GRAPH_BREAK_EAGER",
                verification_status="VERIFICATION_FAILED" if (mod_failed or runtime_crash_reason) else "UNVERIFIED_EAGER",
                gates_passed=int(module_oracle_audit.get("gates_passed", 0)) if (mod_failed and module_oracle_audit) else 0,
                gates_total=12,
                runtime_ms=round(total_med_ms, 5),
                op_summary=module_display_name,
                silicon_id=effective_silicon_id,
                reference_provenance=oracle.ref_backend.provenance_tag,
                fallback_or_break_reason=fallback_reason,
                fwd_max_err_vs_fp64=mod_fwd_err,
                bwd_max_err_vs_fp64=mod_bwd_err,
            )
        )

    compiled_artifact_file = ""
    compiled_artifact_sha256 = ""
    if compile_locally and verified_compiled_fragments:
        compiled_artifact_file, compiled_artifact_sha256 = emit_local_compiled_artifact(
            module_name=type(module).__name__,
            target_silicon_contract=target_silicon_contract,
            executed_device=executed_device,
            live_target_hardware_verified=live_target_hardware_verified,
            verified_fragments=verified_compiled_fragments,
            out_dir=raw_cache_dir,
        )

    extra_meta: dict[str, Any] = {
        "explicit_reference_supplied": reference_module is not None,
        "module_12gate_passed": bool(module_oracle_audit.get("all_12_passed")) if module_oracle_audit else None,
        "module_12gate_passed_count": int(module_oracle_audit.get("gates_passed", 0)) if module_oracle_audit else None,
    }
    if runtime_crash_reason:
        extra_meta["runtime_exception_isolated"] = runtime_crash_reason
    if local_synth is not None:
        extra_meta["causal_cliff_cache_state_sha256"] = local_synth.cache.state_hash()

    receipt = build_module_coverage_receipt(
        module_name=module_display_name,
        mode=mode_str,
        cli_command=effective_cli_cmd,
        silicon_id=effective_silicon_id,
        executed_device=executed_device,
        target_silicon_contract=target_silicon_contract,
        live_target_hardware_verified=live_target_hardware_verified,
        fragments=coverage_entries,
        total_module_runtime_ms=total_med_ms,
        telemetry_enabled=telemetry_enabled,
        extra_metadata=extra_meta,
        compiled_artifact_file=compiled_artifact_file,
        compiled_artifact_sha256=compiled_artifact_sha256,
        signing_key_path=signing_key_path,
    )
    return CapturedModulePlan(
        module_name=module_display_name,
        silicon_id=effective_silicon_id,
        captured_fragments=captured_records,
        break_reasons=classified_breaks,
        total_module_runtime_ms=total_med_ms,
        receipt=receipt,
        module_oracle_audit=module_oracle_audit,
    )
