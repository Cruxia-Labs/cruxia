"""Unified `cruxia` CLI (`qualify`, `gate`, `compile`, `downcast`, `compile-shader`, `verify-receipt`).

Enforces `CRUXIA_NO_TELEMETRY=1` (`--no-telemetry` immutable airgapped default), T3 Day-0 IP Firewall
(`Zero Customer or Trial Code Ever Trains Our Weights`), honest physical hardware provenance, and
offline Ed25519 `.crux` v2 receipt signing & verification.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable

import torch.nn as nn

from .capture import capture_and_qualify_module
from .declarative import DeclarativeASTViolationError, parse_and_build_declarative_workload
from .firewall import (
    CRUXIA_NO_TELEMETRY,
    DEFAULT_NO_TELEMETRY,
    FIREWALL_POLICY_STATEMENT,
    IPFirewallViolationError,
    ProvenanceManifest,
    sanitize_workspace_paths,
    scrub_secrets,
    validate_trajectory_archival,
)
from .receipts import format_receipt_json, verify_crux_receipt, write_coverage_receipt
from .synthesizer import EnterpriseSynthesisUnavailableError
from .tiers import (
    PRICING_URL,
    activate_offline_fleet_token,
    format_ease_ladder_table,
    get_ease_catalog_dict,
)

os.environ.setdefault("CRUXIA_NO_TELEMETRY", CRUXIA_NO_TELEMETRY)


def _load_target_factory(spec_str: str) -> Callable[[], Any]:
    """Load `path/to/file.py:factory_fn` returning `(nn.Module, example_args_tuple)` (or `nn.Module` for `--reference`)."""
    if ":" not in spec_str:
        raise ValueError(f"Target spec {spec_str!r} must have format `path/to/file.py:factory_fn`")
    file_part, fn_name = spec_str.rsplit(":", 1)
    mod_path = Path(file_part).resolve()
    if not mod_path.is_file():
        raise FileNotFoundError(f"Module file not found: {sanitize_workspace_paths(str(mod_path))}")
    spec = importlib.util.spec_from_file_location(f"cruxia_user_mod_{mod_path.stem}", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {sanitize_workspace_paths(str(mod_path))}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, fn_name):
        raise AttributeError(f"Factory `{fn_name}` not found in {sanitize_workspace_paths(str(mod_path))}")
    return getattr(mod, fn_name)


def build_arg_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="cruxia",
        description=f"Cruxia Verified Multi-Silicon PyTorch Compiler ({FIREWALL_POLICY_STATEMENT})",
    )
    parser.add_argument("-V", "--version", action="version", version=f"cruxia {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_firewall_flags(sp: argparse.ArgumentParser) -> None:
        tel_group = sp.add_mutually_exclusive_group()
        tel_group.add_argument(
            "--no-telemetry",
            dest="no_telemetry",
            action="store_true",
            default=DEFAULT_NO_TELEMETRY,
            help="Airgapped zero-egress mode (DEFAULT: enabled, CRUXIA_NO_TELEMETRY=1).",
        )
        tel_group.add_argument(
            "--enable-internal-trajectory-archival",
            dest="no_telemetry",
            action="store_false",
            help="Restricted strictly to Cruxia internal research or verified permissive public OSS manifests.",
        )
        sp.add_argument(
            "--provenance",
            default="customer_vpc",
            help="Provenance class for IP firewall check (default: customer_vpc -> hard-blocked from training).",
        )
        sp.add_argument("--study-id", default="", help="Internal study/job identifier when internal provenance is used")

    def _add_qualify_compile_flags(sp: argparse.ArgumentParser, *, allow_declarative: bool) -> None:
        if allow_declarative:
            sp.add_argument(
                "target",
                nargs="?",
                default=None,
                help="Python module factory `path/to/script.py:build_workload` returning `(module, example_args)`",
            )
            sp.add_argument(
                "--declarative-op",
                default=None,
                help="AST-allowlisted pure `torch.*` / `F.*` tensor expression (alternative to positional `target`)",
            )
            sp.add_argument(
                "--reference",
                default=None,
                help="Explicit reference factory `path/to/ref.py:build_ref` for 12-gate FP64 differential qualification",
            )
            sp.add_argument(
                "--strict",
                action="store_true",
                default=False,
                help="Fail closed (exit code 3) if any eager graph break prevents 100%% whole-module verification",
            )
        else:
            sp.add_argument(
                "target",
                help="Python module factory `path/to/script.py:build_workload` returning `(module, example_args)`",
            )
        sp.add_argument(
            "--silicon",
            default=None,
            help="Target silicon contract (defaults to actual detected local device; e.g. nvidia_sm90_hopper, nvidia_sm80_ampere, nvidia_sm89_ada, nvidia_sm100_blackwell, amd_gfx942_mi300x, aws_trn1_trn2_neuron)",
        )
        sp.add_argument(
            "--out-receipt",
            default=None,
            help="Output path for the Ed25519-signed fragment-level .crux v2 JSON receipt",
        )
        _add_firewall_flags(sp)

    p_qualify = sub.add_parser("qualify", help="Capture FX fragments, run 12-gate FP64 differential audit, and emit signed receipt")
    _add_qualify_compile_flags(p_qualify, allow_declarative=True)

    p_gate = sub.add_parser("gate", help="Alias for `cruxia qualify`")
    _add_qualify_compile_flags(p_gate, allow_declarative=True)

    p_compile = sub.add_parser("compile", help="Capture FX fragments, verify & compile 12/12 local kernels, and emit signed receipt")
    _add_qualify_compile_flags(p_compile, allow_declarative=True)
    p_compile.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for verified compiled Python/FX wrapper artifacts (default: $CRUXIA_CACHE_DIR or .cruxia_cache)",
    )
    p_compile.add_argument(
        "--cloud-synthesize",
        action="store_true",
        default=False,
        help="Request multi-model cluster H100/B200/MI300X kernel synthesis (requires Enterprise VPC license; fails closed offline)",
    )

    p_downcast = sub.add_parser(
        "downcast",
        help="Compile FP64 module into algebraically re-anchored FP32 certified across 12 FP64 differential checks",
    )
    _add_qualify_compile_flags(p_downcast, allow_declarative=False)
    p_downcast.add_argument("--max-rel-err", type=float, default=1.5e-4, help="Hard relative error ceiling vs FP64")
    p_downcast.add_argument("--max-abs-err", type=float, default=1.5e-4, help="Hard absolute error ceiling vs FP64")

    p_shader = sub.add_parser(
        "compile-shader",
        help="Run 13th Hardware Gate (Static VGPR, Dormant-Branch Fission, 0-LUT White-Furnace FP64) & emit WGSL/HLSL/MSL/GLSL",
    )
    p_shader.add_argument("kernel_name", help="Logical kernel name (e.g. wafer_microscope_fp32 or radar_77ghz_rcs)")
    p_shader.add_argument(
        "--arch",
        default="apple_agx_metal",
        help="GPU architecture contract (apple_agx_metal, amd_rdna3_hlsl, nvidia_sm89_hlsl, webgpu_wgsl, webgl2_glsl)",
    )
    p_shader.add_argument("--out-dir", default=None, help="Optional directory to write emitted .wgsl/.hlsl/.metal/.glsl files")
    p_shader.add_argument("--out-receipt", default=None, help="Output path for signed Gate-13 .crux v2 JSON receipt")
    p_shader.add_argument(
        "--no-auto-optimize",
        action="store_true",
        default=False,
        help="Audit raw unoptimized IR directly (verifying fail-closed VGPR-spill & furnace-loss rejection)",
    )
    _add_firewall_flags(p_shader)

    p_rcv = sub.add_parser(
        "reactor-robotics-cv",
        help="Run 5-pillar Standalone-CV (SAR/InSAR) & Robotics Hardware/Movement 60/60 FP64 Differential Reactor",
    )
    p_rcv.add_argument("--out-receipt", default=None, help="Output path for signed 5-pillar .crux v2 suite JSON receipt")
    _add_firewall_flags(p_rcv)

    p_arb = sub.add_parser(
        "arbitrage-bench",
        help="Execute 6 pure-FP32 differential laws & production workloads (77 GHz Radar+EKF, 10,000 km 3DGS, Stiff PDE) vs FP64",
    )
    p_arb.add_argument("--batch-scale", type=int, default=1, help="Batch multiplier for workload scaling (default: 1)")
    p_arb.add_argument("--out-receipt", default=None, help="Output path for signed .crux v2 arbitrage receipt")
    _add_firewall_flags(p_arb)

    p_sba = sub.add_parser(
        "subbyte-bench",
        help="Verify 3-tier bit-exact order-invariant sub-byte AllReduce (12.36x WAN / 5.12x zero-zlib) across 5 reduction trees",
    )
    p_sba.add_argument("--ranks", type=int, default=8, help="Simulated rank count (default: 8)")
    p_sba.add_argument("--elements", type=int, default=65536, help="Elements per rank tensor (default: 65536)")
    p_sba.add_argument("--out-receipt", default=None, help="Output path for signed .crux v2 sub-byte AllReduce receipt")
    _add_firewall_flags(p_sba)

    p_verify = sub.add_parser(
        "verify-receipt",
        help="Verify a .crux v2 receipt's canonical SHA-256 digest and Ed25519 signature 100%% offline",
    )
    p_verify.add_argument("receipt_path", help="Path to `<receipt.crux.json>` file to verify offline")
    p_verify.add_argument(
        "--pubkey",
        default=None,
        help="Optional pinned Ed25519 public key (unpadded base64url 32B, 64-char hex, or 16-char SHA-256 prefix)",
    )

    p_lic = sub.add_parser(
        "license-status",
        help="Inspect offline single-GPU free developer tier vs. Ed25519 multi-GPU cluster license status (0 network calls)",
    )
    p_lic.add_argument("--silicon", default=None, help="Optional target silicon contract to verify authorization")

    p_tiers = sub.add_parser(
        "tiers",
        help="Display the 4-level integration ease catalog, self-serve cluster pass tiers, and SBOM links (0 network calls)",
    )
    p_tiers.add_argument("--json", dest="as_json", action="store_true", default=False, help="Emit machine-readable JSON")
    p_tiers.add_argument("--ease", type=int, choices=[0, 1, 2, 3], default=None, help="Filter by integration ease level (0..3)")

    p_act = sub.add_parser(
        "activate",
        help="Verify an offline Ed25519 crxlic2_... token and store it at ~/.cruxia/fleet.crux-license.json (0 network calls)",
    )
    p_act.add_argument("token", help="Offline `crxlic2_...` token string or path to `.crux-license.json` file")
    p_act.add_argument("--dest", default=None, help="Optional custom destination path (default: ~/.cruxia/fleet.crux-license.json)")

    return parser


def _emit_immutable_signed_receipt(receipt: dict[str, Any], out_receipt_path: str | None) -> None:
    """Write the exact same signed receipt JSON bytes to `--out-receipt` (if requested) and `stdout`."""
    rendered = format_receipt_json(receipt)
    if out_receipt_path:
        write_coverage_receipt(receipt, out_receipt_path)
    sys.stdout.write(rendered)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Hard-reject any `--telemetry` opt-in attempt across all CLI invocations (`rc = 2`)
    if any(tok == "--telemetry" or tok.startswith("--telemetry=") for tok in raw_argv):
        sys.stderr.write(
            "[CRUXIA IP FIREWALL BLOCKED] `--telemetry` is permanently prohibited "
            f"(CRUXIA_NO_TELEMETRY={CRUXIA_NO_TELEMETRY} immutable airgapped default).\n"
        )
        return 2

    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "verify-receipt":
        rec_path = Path(args.receipt_path)
        if not rec_path.is_file():
            err_doc = {"ok": False, "error": f"Receipt file not found: {sanitize_workspace_paths(str(rec_path))}"}
            sys.stderr.write(f"[CRUXIA VERIFY FAILED] {err_doc['error']}\n")
            sys.stdout.write(json.dumps(err_doc, indent=2, sort_keys=True) + "\n")
            return 1
        try:
            doc = json.loads(rec_path.read_text(encoding="utf-8"))
        except Exception as exc:
            err_doc = {"ok": False, "error": f"Malformed receipt JSON: {scrub_secrets(str(exc))}"}
            sys.stderr.write(f"[CRUXIA VERIFY FAILED] {err_doc['error']}\n")
            sys.stdout.write(json.dumps(err_doc, indent=2, sort_keys=True) + "\n")
            return 1
        ver = verify_crux_receipt(doc, expected_pubkey=args.pubkey)
        sys.stdout.write(json.dumps(ver, indent=2, sort_keys=True) + "\n")
        if not ver.get("ok"):
            sys.stderr.write(f"[CRUXIA VERIFY FAILED] {ver.get('error')}\n")
            return 1
        return 0

    if args.command == "tiers":
        if args.as_json:
            sys.stdout.write(json.dumps(get_ease_catalog_dict(ease_filter=args.ease), indent=2, sort_keys=True) + "\n")
        else:
            sys.stdout.write(format_ease_ladder_table(ease_filter=args.ease))
        return 0

    if args.command == "activate":
        dest_p = Path(args.dest) if args.dest else None
        try:
            res = activate_offline_fleet_token(str(args.token), dest_path=dest_p)
        except Exception as exc:
            err_doc = {"ok": False, "error": scrub_secrets(sanitize_workspace_paths(str(exc)))}
            sys.stderr.write(f"[CRUXIA ACTIVATE FAILED] {err_doc['error']}\n")
            sys.stdout.write(json.dumps(err_doc, indent=2, sort_keys=True) + "\n")
            return 1
        out_clean = dict(res)
        if "saved_license_file" in out_clean and dest_p is None:
            out_clean["saved_license_file"] = "~/.cruxia/fleet.crux-license.json"
        sys.stdout.write(json.dumps(out_clean, indent=2, sort_keys=True) + "\n")
        if not res.get("ok"):
            sys.stderr.write(f"[CRUXIA ACTIVATE FAILED] {res.get('error')}\n")
            return 1
        return 0

    if args.command == "license-status":
        try:
            import cruxia_runtime as _rt
        except ImportError:
            doc = {
                "install_hint": 'pip install "cruxia[runtime]==0.2.1"',
                "ok": True,
                "pricing_url": PRICING_URL,
                "runtime_installed": False,
                "telemetry_policy": "CRUXIA_NO_TELEMETRY=1",
                "tier": "OPEN_QUALIFIER_ONLY",
            }
            sys.stdout.write(json.dumps(doc, indent=2, sort_keys=True) + "\n")
            return 0
        st = _rt.inspect_license_and_topology(silicon_target=args.silicon)
        st["pricing_url"] = PRICING_URL
        st["runtime_installed"] = True
        st["runtime_version"] = getattr(_rt, "__version__", "unknown")
        sys.stdout.write(json.dumps(st, indent=2, sort_keys=True) + "\n")
        if not st.get("ok"):
            sys.stderr.write(f"[CRUXIA FLEET LICENSE REQUIRED] {st.get('error')}\n")
            sys.stderr.write(format_ease_ladder_table())
            return 4
        return 0

    telemetry_enabled = not bool(args.no_telemetry)
    if telemetry_enabled:
        manifest = ProvenanceManifest(
            provenance=str(args.provenance),
            study_or_job_id=str(args.study_id),
        )
        try:
            validate_trajectory_archival(manifest, telemetry_enabled=True)
        except IPFirewallViolationError as exc:
            sys.stderr.write(f"[CRUXIA IP FIREWALL BLOCKED] {exc}\n")
            return 2

    if args.command == "compile" and getattr(args, "cloud_synthesize", False):
        err = EnterpriseSynthesisUnavailableError(
            "Multi-model cluster H100/B200/MI300X kernel synthesis (`--cloud-synthesize`) requires an "
            "Enterprise VPC license and airgapped VPC synthesis appliance. Omit `--cloud-synthesize` "
            "to run 12-gate verified local compilation."
        )
        sys.stderr.write(f"[CRUXIA ENTERPRISE SYNTHESIS REQUIRED] {err}\n")
        return 2

    if args.command in ("compile-shader", "reactor-robotics-cv", "arbitrage-bench", "subbyte-bench", "downcast"):
        try:
            import cruxia_runtime as _rt
        except ImportError:
            sys.stderr.write(
                f"[CRUXIA RUNTIME REQUIRED] `cruxia {args.command}` requires the closed-core binary runtime "
                "(free on 1 GPU, CRUXIA_NO_TELEMETRY=1): `pip install cruxia-runtime` or `pip install 'cruxia[runtime]'`.\n"
            )
            return 2

        if args.command == "compile-shader":
            try:
                res = _rt.execute_shader_compilation(
                    str(args.kernel_name),
                    arch_target=str(args.arch),
                    auto_optimize=not bool(args.no_auto_optimize),
                    telemetry_enabled=telemetry_enabled,
                )
            except _rt.CruxiaFleetLicenseRequiredError as exc:
                sys.stderr.write(f"[CRUXIA FLEET LICENSE REQUIRED] {exc}\n")
                return 4
            receipt = res["receipt"]
            if args.out_dir and res["certified"]:
                out_dir_p = Path(args.out_dir).resolve()
                out_dir_p.mkdir(parents=True, exist_ok=True)
                ext_map = {"wgsl": "wgsl", "hlsl": "hlsl", "msl": "metal", "glsl": "glsl"}
                for tgt, code in res["targets"].items():
                    (out_dir_p / f"{args.kernel_name}.{ext_map[tgt]}").write_text(code, encoding="utf-8")
            _emit_immutable_signed_receipt(receipt, args.out_receipt)
            return 0 if res["certified"] else 3

        if args.command == "reactor-robotics-cv":
            try:
                suite = _rt.execute_robotics_suite()
            except _rt.CruxiaFleetLicenseRequiredError as exc:
                sys.stderr.write(f"[CRUXIA FLEET LICENSE REQUIRED] {exc}\n")
                return 4
            _emit_immutable_signed_receipt(suite, args.out_receipt)
            return 0 if suite["all_pillars_certified"] else 3

        if args.command == "arbitrage-bench":
            try:
                suite = _rt.execute_production_arbitrage_suite(batch_scale=int(args.batch_scale))
            except _rt.CruxiaFleetLicenseRequiredError as exc:
                sys.stderr.write(f"[CRUXIA FLEET LICENSE REQUIRED] {exc}\n")
                return 4
            _emit_immutable_signed_receipt(suite, args.out_receipt)
            return 0 if suite["all_workloads_certified"] else 3

        if args.command == "subbyte-bench":
            try:
                suite = _rt.execute_subbyte_allreduce_suite(
                    num_ranks=int(args.ranks),
                    num_elements=int(args.elements),
                )
            except _rt.CruxiaFleetLicenseRequiredError as exc:
                sys.stderr.write(f"[CRUXIA FLEET LICENSE REQUIRED] {exc}\n")
                return 4
            _emit_immutable_signed_receipt(suite, args.out_receipt)
            return 0 if suite["all_tiers_certified"] else 3

    decl_expr = getattr(args, "declarative_op", None)
    if decl_expr is not None and args.target is not None:
        sys.stderr.write("[CRUXIA CLI ERROR] Specify either positional `target` or `--declarative-op`, not both.\n")
        return 2
    if decl_expr is None and not args.target:
        sys.stderr.write("[CRUXIA CLI ERROR] Missing workload: provide `path/to/module.py:factory` or `--declarative-op`.\n")
        return 2

    if decl_expr is not None:
        try:
            module, example_args = parse_and_build_declarative_workload(str(decl_expr))
        except DeclarativeASTViolationError as exc:
            sys.stderr.write(f"[CRUXIA DECLARATIVE AST BLOCKED] {exc}\n")
            return 2
    else:
        try:
            factory = _load_target_factory(str(args.target))
            workload = factory()
        except Exception as exc:
            sys.stderr.write(f"[CRUXIA TARGET LOAD ERROR] {scrub_secrets(sanitize_workspace_paths(str(exc)))}\n")
            return 1
        if not (isinstance(workload, tuple) and len(workload) == 2):
            sys.stderr.write("Target factory must return `(nn.Module, tuple_of_example_args)`.\n")
            return 1
        module, example_args = workload
        if not isinstance(example_args, (tuple, list)):
            example_args = (example_args,)

    if args.command == "downcast":
        try:
            res = _rt.execute_downcast_audit(
                module,
                tuple(example_args),
                silicon_target=args.silicon,
                max_rel_err=float(args.max_rel_err),
                max_abs_err=float(args.max_abs_err),
                telemetry_enabled=telemetry_enabled,
            )
        except _rt.CruxiaFleetLicenseRequiredError as exc:
            sys.stderr.write(f"[CRUXIA FLEET LICENSE REQUIRED] {exc}\n")
            return 4
        receipt = res["receipt"]
        _emit_immutable_signed_receipt(receipt, args.out_receipt)
        return 0 if receipt["certified"] else 3

    ref_module: Any = None
    ref_spec = getattr(args, "reference", None)
    if ref_spec:
        try:
            ref_factory = _load_target_factory(str(ref_spec))
            ref_obj = ref_factory()
            if isinstance(ref_obj, tuple) and len(ref_obj) == 2:
                ref_module = ref_obj[0]
            elif isinstance(ref_obj, nn.Module) or callable(ref_obj):
                ref_module = ref_obj
            else:
                sys.stderr.write("`--reference` factory must return `(ref_module, example_args)` or `ref_module`.\n")
                return 1
        except Exception as exc:
            sys.stderr.write(f"[CRUXIA REFERENCE LOAD ERROR] {scrub_secrets(sanitize_workspace_paths(str(exc)))}\n")
            return 1

    is_compile = args.command == "compile"
    cli_cmd_label = "qualify" if args.command in ("qualify", "gate") else "compile"
    plan = capture_and_qualify_module(
        module,
        tuple(example_args),
        reference_module=ref_module,
        silicon_target=args.silicon,
        compile_locally=is_compile,
        out_dir=getattr(args, "out_dir", None) if is_compile else None,
        cli_command=cli_cmd_label,
        verify_fragments_12gate=True,
        telemetry_enabled=telemetry_enabled,
    )
    receipt = plan.receipt
    _emit_immutable_signed_receipt(receipt, args.out_receipt)

    frags = receipt.get("fragments") or []
    any_hard_fail = any(
        isinstance(f, dict) and f.get("verification_status") in ("VERIFICATION_FAILED", "UNSUPPORTED_DTYPE", "INCONCLUSIVE_TIMEOUT")
        for f in frags
    )
    if any_hard_fail or int(receipt.get("verified_12_of_12_fragment_count", 0)) == 0:
        return 3
    if getattr(args, "strict", False) and not bool(receipt.get("whole_module_verified")):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
