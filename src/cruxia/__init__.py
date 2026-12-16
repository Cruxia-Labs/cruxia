"""Cruxia — Verified Multi-Silicon 12-Gate PyTorch Qualifier & `.crux` v2 Receipt Engine."""
from __future__ import annotations

import os

__version__ = "0.1.2"
os.environ.setdefault("CRUXIA_NO_TELEMETRY", "1")


def enable_cuda_runtime() -> tuple[str, ...]:
    """Load `cruxia-runtime` and register `backend='cruxia'`, `backend='cruxia_downcast'`, & `backend='cruxia_auto'`."""
    try:
        import cruxia_runtime as _rt
    except ImportError as exc:
        raise RuntimeError(
            "Install the closed-core binary runtime (free on 1 GPU, CRUXIA_NO_TELEMETRY=1): "
            "`pip install cruxia-runtime` or `pip install 'cruxia[runtime]'`."
        ) from exc
    return _rt.register_torch_compile_backends()

from .accounting import (
    DEFAULT_BUCKET_CAPS_USD,
    TOTAL_HARD_CAP_USD,
    CruxiaAccountingLedger,
    ModalSandboxGuard,
    SpendCircuitBreakerError,
    compute_modal_hourly_rate_usd,
    drain_modal_app_and_verify_zero_orphans,
)
from .capture import CapturedFragmentRecord, CapturedModulePlan, capture_and_qualify_module
from .declarative import (
    DeclarativeASTViolationError,
    DeclarativeTensorOpModule,
    parse_and_build_declarative_workload,
    validate_declarative_tensor_ast,
)
from .firewall import (
    CRUXIA_NO_TELEMETRY,
    DEFAULT_NO_TELEMETRY,
    FIREWALL_POLICY_STATEMENT,
    IPFirewallViolationError,
    ProvenanceManifest,
    sanitize_receipt_value,
    sanitize_workspace_paths,
    scrub_secrets,
    validate_trajectory_archival,
)
from .oracle import (
    ALLOWED_DTYPE_SET,
    ArgSpec,
    CruxiaDifferentialOracle,
    FP64ReferenceDispatchMode,
    HostCPUContractSimulationBackend,
    HostCPUExactFP64Bridge,
    LocalHostCPUFP64ReferenceBackend,
    OnDeviceFP64ReferenceBackend,
    SubgraphContract,
    clone_preserving_exact_strides,
    execute_automatic_fp64_reference,
    make_noncontiguous_strided_view,
    run_isolated_subprocess_evaluation,
)
from .precision import (
    SILICON_CONTRACTS,
    SiliconPrecisionContract,
    canonicalize_and_quantize_fp8,
    detect_available_host_device,
    detect_executed_device,
    detect_local_cuda_silicon_contract,
    get_silicon_contract,
    is_target_silicon_physically_present,
    parameterize_num_warps,
    resolve_hardware_provenance,
)
from .primitives import (
    PRIMITIVE_BANK_PROMPT_GUIDANCE,
    format_u4_standalone_kernel_source,
    online_logsumexp_2pass,
    online_softcap_cross_entropy_2pass,
    online_softmax_2pass,
    tiled_rmsnorm_2pass,
)
from .receipts import (
    RECEIPT_SIGNATURE_DOMAIN,
    FragmentCoverageEntry,
    b64u_decode_strict,
    b64u_encode,
    build_module_coverage_receipt,
    canonical_crux_v2_bytes,
    finalize_and_sign_receipt,
    format_receipt_json,
    load_or_create_operator_signing_key,
    sha256_hex,
    verify_crux_receipt,
    write_coverage_receipt,
)
from .synthesizer import (
    CruxCausalCliffCache,
    EnterpriseSynthesisUnavailableError,
    LocalVerifiedSynthesizer,
    MultiFamilySynthesizer,
    SynthModelSpec,
    build_synthesis_prompts,
    discover_synthesis_models,
    emit_local_compiled_artifact,
    optimize_fx_fragment_locally,
)

__all__ = [
    "__version__",
    "ALLOWED_DTYPE_SET",
    "ArgSpec",
    "CRUXIA_NO_TELEMETRY",
    "CapturedFragmentRecord",
    "CapturedModulePlan",
    "CruxCausalCliffCache",
    "CruxiaAccountingLedger",
    "CruxiaDifferentialOracle",
    "DEFAULT_BUCKET_CAPS_USD",
    "DEFAULT_NO_TELEMETRY",
    "DeclarativeASTViolationError",
    "DeclarativeTensorOpModule",
    "EnterpriseSynthesisUnavailableError",
    "FIREWALL_POLICY_STATEMENT",
    "FP64ReferenceDispatchMode",
    "FragmentCoverageEntry",
    "HostCPUContractSimulationBackend",
    "HostCPUExactFP64Bridge",
    "IPFirewallViolationError",
    "LocalHostCPUFP64ReferenceBackend",
    "LocalVerifiedSynthesizer",
    "ModalSandboxGuard",
    "MultiFamilySynthesizer",
    "OnDeviceFP64ReferenceBackend",
    "PRIMITIVE_BANK_PROMPT_GUIDANCE",
    "ProvenanceManifest",
    "RECEIPT_SIGNATURE_DOMAIN",
    "SILICON_CONTRACTS",
    "SiliconPrecisionContract",
    "SpendCircuitBreakerError",
    "SubgraphContract",
    "SynthModelSpec",
    "TOTAL_HARD_CAP_USD",
    "b64u_decode_strict",
    "b64u_encode",
    "build_module_coverage_receipt",
    "build_synthesis_prompts",
    "canonical_crux_v2_bytes",
    "canonicalize_and_quantize_fp8",
    "capture_and_qualify_module",
    "clone_preserving_exact_strides",
    "compute_modal_hourly_rate_usd",
    "detect_available_host_device",
    "detect_executed_device",
    "detect_local_cuda_silicon_contract",
    "discover_synthesis_models",
    "drain_modal_app_and_verify_zero_orphans",
    "emit_local_compiled_artifact",
    "enable_cuda_runtime",
    "execute_automatic_fp64_reference",
    "finalize_and_sign_receipt",
    "format_receipt_json",
    "format_u4_standalone_kernel_source",
    "get_silicon_contract",
    "is_target_silicon_physically_present",
    "load_or_create_operator_signing_key",
    "make_noncontiguous_strided_view",
    "online_logsumexp_2pass",
    "online_softcap_cross_entropy_2pass",
    "online_softmax_2pass",
    "optimize_fx_fragment_locally",
    "parameterize_num_warps",
    "parse_and_build_declarative_workload",
    "resolve_hardware_provenance",
    "run_isolated_subprocess_evaluation",
    "sanitize_receipt_value",
    "sanitize_workspace_paths",
    "scrub_secrets",
    "sha256_hex",
    "tiled_rmsnorm_2pass",
    "validate_declarative_tensor_ast",
    "validate_trajectory_archival",
    "verify_crux_receipt",
    "write_coverage_receipt",
]
