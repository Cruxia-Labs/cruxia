"""Local unit & integration test suite for `cruxia` Phase 0 before Modal H100 live silicon freeze."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

from cruxia import (
    ArgSpec,
    CruxiaAccountingLedger,
    CruxiaDifferentialOracle,
    HostCPUExactFP64Bridge,
    IPFirewallViolationError,
    ProvenanceManifest,
    SpendCircuitBreakerError,
    SubgraphContract,
    canonicalize_and_quantize_fp8,
    capture_and_qualify_module,
    get_silicon_contract,
    parameterize_num_warps,
    run_isolated_subprocess_evaluation,
    validate_trajectory_archival,
)
from cruxia.phase0_controls import CLEAN_3D_4D_5D_CONTROLS, PLANTED_SUBTLE_BUGS, TRIAD_U1_TO_U4_WORKLOADS


def test_t3_ip_firewall() -> None:
    # 1. Default airgapped (--no-telemetry) hard-blocks archival
    internal_m = ProvenanceManifest(provenance="cruxia_internal_t1_t2", study_or_job_id="internal-verify-01")
    try:
        validate_trajectory_archival(internal_m, telemetry_enabled=False)
        raise AssertionError("Expected airgapped default to block archival")
    except IPFirewallViolationError:
        pass

    # 2. Customer VPC and T4 external trial are 100% hard-blocked EVEN WITH user_opt_in=True and telemetry_enabled=True!
    for blocked_prov in ("customer_vpc", "t4_external_trial", "t4_sandbox", "concierge_voucher", "unknown"):
        m_blocked = ProvenanceManifest(provenance=blocked_prov, study_or_job_id="job1", user_opt_in=True)
        try:
            validate_trajectory_archival(m_blocked, telemetry_enabled=True)
            raise AssertionError(f"Expected {blocked_prov} to be hard-blocked!")
        except IPFirewallViolationError:
            pass

    # 3. Internal T1/T2 and permissive public OSS with 40-char SHA succeed when explicitly enabled
    ok_int = validate_trajectory_archival(internal_m, telemetry_enabled=True)
    assert ok_int["archival_permitted"] is True

    oss_m = ProvenanceManifest(
        provenance="permissive_public_oss",
        study_or_job_id="oss-sweep",
        spdx_license="Apache-2.0",
        oss_repo_url="https://github.com/vllm-project/vllm",
        oss_commit_sha="a" * 40,
    )
    ok_oss = validate_trajectory_archival(oss_m, telemetry_enabled=True)
    assert ok_oss["archival_permitted"] is True

    # Non-permissive GPL license is hard-blocked
    gpl_m = ProvenanceManifest(
        provenance="permissive_public_oss",
        study_or_job_id="gpl-sweep",
        spdx_license="GPL-3.0",
        oss_repo_url="https://github.com/example/repo",
        oss_commit_sha="b" * 40,
    )
    try:
        validate_trajectory_archival(gpl_m, telemetry_enabled=True)
        raise AssertionError("Expected GPL-3.0 to be blocked!")
    except IPFirewallViolationError:
        pass


def test_silicon_precision_contracts_and_amd_fnuz() -> None:
    nv = get_silicon_contract("nvidia_sm90_hopper")
    amd = get_silicon_contract("amd_gfx942_mi300x")
    trn = get_silicon_contract("aws_trn1_trn2_neuron")

    assert nv.fp8_max_representable == 448.0 and nv.warp_or_wavefront_width == 32
    assert amd.fp8_max_representable == 240.0 and amd.warp_or_wavefront_width == 64 and amd.fp8_hex_0x80_is_nan is True
    assert trn.has_on_chip_fp64 is False and trn.requires_host_cpu_fp64_bridge is True

    assert parameterize_num_warps(256, "nvidia_sm90_hopper") == 8
    assert parameterize_num_warps(256, "amd_gfx942_mi300x") == 4

    x = torch.tensor([[-0.0, 0.0, 300.0, -300.0]], dtype=torch.bfloat16)
    deq_amd, _ = canonicalize_and_quantize_fp8(x, "amd_gfx942_mi300x")
    assert not torch.isnan(deq_amd).any()


def test_fail_closed_unsupported_dtype_and_timeout() -> None:
    oracle = CruxiaDifferentialOracle(device="cpu")
    bad_contract = SubgraphContract(
        op_id="bad_complex_op",
        title="Unsupported Complex64 Test",
        precision_tier="fp32",
        approx_io_bytes_prod=128,
        args=(ArgSpec("z", (8, 8), (8, 8), (7, 7), "complex64", "activation", True),),
    )
    res = oracle.run_all_12_gates(lambda z: z, lambda z: z, bad_contract)
    assert res["all_12_passed"] is False and res["verdict"] == "UNSUPPORTED_DTYPE"

    # Subprocess timeout fail-closed check
    hang_res = run_isolated_subprocess_evaluation(
        "import time; time.sleep(5)",
        {"test": 1},
        timeout_seconds=0.4,
    )
    assert hang_res["all_12_passed"] is False and hang_res["verdict"] == "INCONCLUSIVE_TIMEOUT"


def test_12_clean_controls_and_10_planted_bugs_cpu_and_host_bridge() -> None:
    oracle = CruxiaDifferentialOracle(device="cpu", silicon_target="nvidia_sm90_hopper")
    for cid, mod, con in CLEAN_3D_4D_5D_CONTROLS:
        # Use test_shape for prod_shape on CPU speed check
        fast_con = SubgraphContract(
            op_id=con.op_id,
            title=con.title,
            precision_tier=con.precision_tier,
            approx_io_bytes_prod=con.approx_io_bytes_prod,
            args=tuple(
                ArgSpec(a.name, a.test_shape, a.test_shape, a.odd_shape, a.dtype, a.kind, a.requires_grad, a.vocab_or_num_classes)
                for a in con.args
            ),
        )
        r = oracle.run_all_12_gates(mod, mod, fast_con)
        assert r["all_12_passed"], f"Clean control {cid} false-positive on CPU: {r['failed_gates']}"

    # Verify HostCPUExactFP64Bridge provenance stamp (Trainium contract)
    trn_oracle = CruxiaDifferentialOracle(
        device="cpu",
        silicon_target="aws_trn1_trn2_neuron",
        reference_backend=HostCPUExactFP64Bridge(device_label="Trainium Device"),
    )
    c01_mod, c01_con = CLEAN_3D_4D_5D_CONTROLS[0][1], CLEAN_3D_4D_5D_CONTROLS[0][2]
    r_trn = trn_oracle.run_all_12_gates(c01_mod, c01_mod, c01_con)
    assert r_trn["all_12_passed"]
    assert r_trn["reference_provenance"] == "Trainium Device Candidate vs. Host-CPU Exact FP64 Reference"

    # Verify 10/10 planted subtle bugs are caught fail-closed
    for bid, ref_mod, bug_fn, con in PLANTED_SUBTLE_BUGS:
        fast_con = SubgraphContract(
            op_id=con.op_id,
            title=con.title,
            precision_tier=con.precision_tier,
            approx_io_bytes_prod=con.approx_io_bytes_prod,
            args=tuple(
                ArgSpec(a.name, a.test_shape, a.test_shape, a.odd_shape, a.dtype, a.kind, a.requires_grad, a.vocab_or_num_classes)
                for a in con.args
            ),
        )
        r_bug = oracle.run_all_12_gates(ref_mod, bug_fn, fast_con)
        assert r_bug["all_12_passed"] is False, f"Planted bug {bid} ESCAPED 12-gate oracle!"


def test_dynamo_capture_and_fragment_receipts_never_mask_breaks() -> None:
    class WholeCleanModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(32, 32)
            self.l2 = nn.Linear(32, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(F.silu(self.l1(x)))

    class DynamicAndCollectiveBreakModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(32, 32)
            self.l2 = nn.Linear(32, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.l1(x))
            # Dynamic data-dependent control flow break!
            if float(h.sum().item()) > -1e9:
                h = h * 1.05
            return F.gelu(self.l2(h))

    x = torch.randn(4, 16, 32, requires_grad=True)
    p_clean = capture_and_qualify_module(WholeCleanModel(), (x,))
    assert p_clean.receipt["whole_module_verified"] is True
    assert p_clean.receipt["unverified_eager_fragment_count"] == 0
    assert p_clean.receipt["pct_module_runtime_verified"] == 100.0

    p_break = capture_and_qualify_module(DynamicAndCollectiveBreakModel(), (x,))
    assert p_break.receipt["whole_module_verified"] is False
    assert p_break.receipt["unverified_eager_fragment_count"] >= 1
    assert p_break.receipt["verified_12_of_12_fragment_count"] >= 2
    assert 0.0 < p_break.receipt["pct_module_runtime_verified"] < 100.0


def test_accounting_circuit_breaker_and_cli() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = CruxiaAccountingLedger(Path(tmp) / "test_acc.sqlite3", total_hard_cap_usd=10.0, bucket_caps_usd={"phase0": 5.0})
        r1 = db.reserve(bucket="phase0", kind="local_synthesis", estimated_max_usd=3.0)
        db.record_synthesis_call(
            reservation_id=r1,
            bucket="phase0",
            phase="test",
            workload_id="w1",
            family="CruxiaLocal",
            model_slug="local/cruxia-primitives-2pass",
            prompt_tokens=1000,
            completion_tokens=500,
            reasoning_tokens=200,
            cost_usd=2.5,
            wall_seconds=1.2,
        )
        try:
            db.reserve(bucket="phase0", kind="local_synthesis", estimated_max_usd=3.0)
            raise AssertionError("Expected bucket circuit breaker at $5.00!")
        except SpendCircuitBreakerError:
            pass

        # Test CLI `cruxia qualify` and `cruxia gate` alias (--no-telemetry default)
        sample_mod = Path(tmp) / "sample_workload.py"
        sample_mod.write_text(
            "import torch, torch.nn as nn\n"
            "class M(nn.Module):\n"
            "    def forward(self, x): return torch.tanh(x * 1.5)\n"
            "def build_workload():\n"
            "    return M(), (torch.randn(4, 16, requires_grad=True),)\n",
            encoding="utf-8",
        )
        for subcmd in ("qualify", "gate", "compile"):
            out_rec = Path(tmp) / f"rec_{subcmd}.json"
            p = subprocess.run(
                [sys.executable, "-m", "cruxia.cli", subcmd, f"{sample_mod}:build_workload", "--out-receipt", str(out_rec)],
                capture_output=True,
                text=True,
                check=True,
            )
            doc = json.loads(p.stdout)
            assert doc["telemetry_enabled"] is False
            assert doc["whole_module_verified"] is True
            assert out_rec.is_file()

        # Verify CLI hard-blocks customer_vpc archival if `--enable-internal-trajectory-archival` is passed
        p_blocked = subprocess.run(
            [
                sys.executable,
                "-m",
                "cruxia.cli",
                "compile",
                f"{sample_mod}:build_workload",
                "--enable-internal-trajectory-archival",
                "--provenance",
                "customer_vpc",
            ],
            capture_output=True,
            text=True,
        )
        assert p_blocked.returncode == 2
        assert "CRUXIA IP FIREWALL BLOCKED" in p_blocked.stderr


if __name__ == "__main__":
    test_t3_ip_firewall()
    test_silicon_precision_contracts_and_amd_fnuz()
    test_fail_closed_unsupported_dtype_and_timeout()
    test_12_clean_controls_and_10_planted_bugs_cpu_and_host_bridge()
    test_dynamo_capture_and_fragment_receipts_never_mask_breaks()
    test_accounting_circuit_breaker_and_cli()
    print("ALL PHASE 0 LOCAL TESTS PASSED 100%!", flush=True)
