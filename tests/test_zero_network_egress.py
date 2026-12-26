"""Automated Airgapped Zero-Egress, Ed25519 Receipt, Hardware-Provenance & C2 Regression Suite.

Designed to run both in-repo (`pytest tests/`) and standalone inside `cruxia-offline-eval-kit`
(`pytest test_zero_network_egress.py` or `python3 test_zero_network_egress.py`).
"""
from __future__ import annotations

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import socket
from typing import Any, Iterator
import urllib.request

import torch
import torch.nn as nn

import cruxia
from cruxia.cli import main as cruxia_cli_main
from cruxia.oracle import CruxiaDifferentialOracle
from cruxia.phase0_controls import CLEAN_3D_4D_5D_CONTROLS, PLANTED_SUBTLE_BUGS
from cruxia.receipts import (
    _ed25519_derive_pubkey,
    _ed25519_sign_bytes,
    _ed25519_verify_bytes,
    b64u_encode,
    canonical_crux_v2_bytes,
    sha256_hex,
    verify_crux_receipt,
)


@contextmanager
def block_all_network_egress() -> Iterator[list[str]]:
    """Monkeypatch OS socket & DNS APIs in-process to block and record any outbound network attempt."""
    events: list[str] = []
    orig_socket = socket.socket
    orig_create_conn = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo
    orig_gethostbyname = socket.gethostbyname
    orig_gethostbyaddr = socket.gethostbyaddr
    orig_urlopen = urllib.request.urlopen

    class _BlockedSocket:
        def __init__(self, family: int = socket.AF_INET, *args: Any, **kwargs: Any) -> None:
            if family in (socket.AF_INET, socket.AF_INET6):
                events.append(f"socket(family={family})")
                raise OSError("AIRGAPPED_GUARD_BLOCKED_AF_INET_SOCKET")
            self._inner = orig_socket(family, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    def _blocked_create_conn(address: Any, *args: Any, **kwargs: Any) -> Any:
        events.append(f"create_connection({address!r})")
        raise OSError("AIRGAPPED_GUARD_BLOCKED_CREATE_CONNECTION")

    def _blocked_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        events.append(f"getaddrinfo({host!r}, {port!r})")
        raise socket.gaierror("AIRGAPPED_GUARD_BLOCKED_DNS")

    def _blocked_gethostbyname(hostname: Any) -> Any:
        events.append(f"gethostbyname({hostname!r})")
        raise socket.gaierror("AIRGAPPED_GUARD_BLOCKED_DNS")

    def _blocked_gethostbyaddr(ip: Any) -> Any:
        events.append(f"gethostbyaddr({ip!r})")
        raise socket.herror("AIRGAPPED_GUARD_BLOCKED_RDNS")

    def _blocked_urlopen(url: Any, *args: Any, **kwargs: Any) -> Any:
        events.append(f"urlopen({url!r})")
        raise urllib.error.URLError("AIRGAPPED_GUARD_BLOCKED_URLOPEN")

    socket.socket = _BlockedSocket  # type: ignore[assignment,misc]
    socket.create_connection = _blocked_create_conn  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = _blocked_gethostbyname  # type: ignore[assignment]
    socket.gethostbyaddr = _blocked_gethostbyaddr  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_urlopen  # type: ignore[assignment]
    try:
        yield events
    finally:
        socket.socket = orig_socket  # type: ignore[assignment,misc]
        socket.create_connection = orig_create_conn  # type: ignore[assignment]
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]
        socket.gethostbyname = orig_gethostbyname  # type: ignore[assignment]
        socket.gethostbyaddr = orig_gethostbyaddr  # type: ignore[assignment]
        urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]


def _run_cli_captured(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    import sys

    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out_buf, err_buf
    try:
        try:
            rc = cruxia_cli_main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    return rc, out_buf.getvalue(), err_buf.getvalue()


def test_version_0_2_2_and_immutable_no_telemetry_default(tmp_path: Path) -> None:
    assert cruxia.__version__ == "0.2.2"
    assert cruxia.CRUXIA_NO_TELEMETRY == "1"
    assert os.environ.get("CRUXIA_NO_TELEMETRY") == "1"

    rc_v, out_v, _ = _run_cli_captured(["--version"])
    assert rc_v == 0
    assert "cruxia 0.2.2" in out_v

    for subcmd in ("qualify", "gate", "compile", "downcast", "compile-shader", "arbitrage-bench", "subbyte-bench"):
        rc_t, _, err_t = _run_cli_captured([subcmd, "--telemetry"])
        assert rc_t == 2
        assert "CRUXIA IP FIREWALL BLOCKED" in err_t


def test_zero_third_party_llm_egress_code_in_package() -> None:
    pkg_dir = Path(cruxia.__file__).resolve().parent
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 12

    forbidden_substrings = (
        "open" + "router",
        "import http" + "x",
        "from http" + "x",
        "urllib." + "request",
        "import " + "requests",
        "from " + "requests",
    )
    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        low = src.lower()
        for bad in forbidden_substrings:
            assert bad not in low, f"Forbidden egress token {bad!r} found in {py_path.name}"


def test_zero_socket_and_dns_egress_across_all_cli_subcommands(tmp_path: Path, monkeypatch: Any) -> None:
    key_file = tmp_path / "operator_ed25519.json"
    cache_dir = tmp_path / "cruxia_local_cache"
    monkeypatch.setenv("CRUXIA_SIGNING_KEY_PATH", str(key_file))
    monkeypatch.setenv("CRUXIA_CACHE_DIR", str(cache_dir))

    # 1. Self-test the network guard first to prove socket/DNS interception works
    with block_all_network_egress() as selftest_events:
        try:
            socket.getaddrinfo("cruxia.ai", 443)
        except OSError:
            pass
        try:
            socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        except OSError:
            pass
    assert len(selftest_events) == 2

    # 2. Write local test workloads (FP32 module + FP64 downcast module)
    mod_file = tmp_path / "airgapped_workloads.py"
    mod_file.write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n\n"
        "class SwiGLUNorm(nn.Module):\n"
        "    def forward(self, x, gate, up, w):\n"
        "        rrms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)\n"
        "        return F.silu(x * rrms * w + gate) * torch.softmax(up, dim=-1)\n\n"
        "def build_fp32():\n"
        "    g = torch.Generator().manual_seed(17)\n"
        "    x = torch.randn(2, 16, 32, generator=g, requires_grad=True)\n"
        "    gate = torch.randn(2, 16, 32, generator=g, requires_grad=True)\n"
        "    up = torch.randn(2, 16, 32, generator=g, requires_grad=True)\n"
        "    w = torch.randn(32, generator=g, requires_grad=True)\n"
        "    return SwiGLUNorm(), (x, gate, up, w)\n\n"
        "class MacroAnchorFP64(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__\n"
        "        super().__init__()\n"
        "        self.register_buffer('a0', torch.tensor([4_200_000.25, -1_500_000.5], dtype=torch.float64))\n"
        "        self.register_buffer('a1', torch.tensor([4_200_000.24, -1_500_000.5], dtype=torch.float64))\n"
        "    def forward(self, delta):\n"
        "        return (self.a0 + delta) - self.a1 + (1.0 - torch.cos(delta))\n\n"
        "def build_fp64():\n"
        "    d = torch.randn(8, 2, dtype=torch.float64) * 1e-4\n"
        "    return MacroAnchorFP64(), (d,)\n",
        encoding="utf-8",
    )

    receipt_paths: list[Path] = []
    with block_all_network_egress() as egress_events:
        # (a) qualify
        rec_q = tmp_path / "qualify.crux.json"
        rc_q, out_q, err_q = _run_cli_captured(
            ["qualify", f"{mod_file}:build_fp32", "--out-receipt", str(rec_q)]
        )
        assert rc_q == 0, err_q
        assert rec_q.read_text(encoding="utf-8") == out_q
        receipt_paths.append(rec_q)

        # (b) compile (real Option 2A local compilation + artifact SHA-256)
        rec_c = tmp_path / "compile.crux.json"
        out_c_dir = tmp_path / "compiled_kernels"
        rc_c, out_c, err_c = _run_cli_captured(
            ["compile", f"{mod_file}:build_fp32", "--out-dir", str(out_c_dir), "--out-receipt", str(rec_c)]
        )
        assert rc_c == 0, err_c
        assert rec_c.read_text(encoding="utf-8") == out_c
        doc_c = json.loads(out_c)
        assert doc_c["mode"] == "compile"
        assert doc_c["cli_command"] == "compile"
        assert len(doc_c["compiled_artifact_sha256"]) == 64
        assert doc_c["compiled_artifact_file"] != ""
        artifact_files = list(out_c_dir.glob("*_compiled_*.py"))
        assert len(artifact_files) == 1
        assert sha256_hex(artifact_files[0].read_bytes()) == doc_c["compiled_artifact_sha256"]
        assert all(len(f["compiled_kernel_sha256"]) == 64 for f in doc_c["fragments"])
        receipt_paths.append(rec_c)

        # (c) --declarative-op on qualify & compile
        rec_dq = tmp_path / "decl_qualify.crux.json"
        rc_dq, out_dq, err_dq = _run_cli_captured(
            ["qualify", "--declarative-op", "F.silu(gate) * up", "--out-receipt", str(rec_dq)]
        )
        assert rc_dq == 0, err_dq
        assert rec_dq.read_text(encoding="utf-8") == out_dq
        receipt_paths.append(rec_dq)

        rec_dc = tmp_path / "decl_compile.crux.json"
        rc_dc, out_dc, err_dc = _run_cli_captured(
            ["compile", "--declarative-op", "torch.softmax(x, dim=-1) * y", "--out-dir", str(out_c_dir), "--out-receipt", str(rec_dc)]
        )
        assert rc_dc == 0, err_dc
        receipt_paths.append(rec_dc)

        # (d) When cruxia_runtime is absent, downcast & compile-shader fail closed cleanly (`rc == 2`)
        import sys as _sys

        with monkeypatch.context() as mp:
            mp.setitem(_sys.modules, "cruxia_runtime", None)
            rec_dw = tmp_path / "downcast.crux.json"
            rc_dw, out_dw, err_dw = _run_cli_captured(
                ["downcast", f"{mod_file}:build_fp64", "--out-receipt", str(rec_dw)]
            )
            assert rc_dw == 2
            assert "CRUXIA RUNTIME REQUIRED" in err_dw

            rec_sh = tmp_path / "shader.crux.json"
            sh_dir = tmp_path / "shaders"
            rc_sh, out_sh, err_sh = _run_cli_captured(
                ["compile-shader", "airgapped_wafer_sdf", "--out-dir", str(sh_dir), "--out-receipt", str(rec_sh)]
            )
            assert rc_sh == 2
            assert "CRUXIA RUNTIME REQUIRED" in err_sh
            rc_ls, out_ls, _ = _run_cli_captured(["license-status"])
            assert rc_ls == 0
            assert json.loads(out_ls)["tier"] == "OPEN_QUALIFIER_ONLY"

        # (f) verify-receipt on every emitted receipt offline
        for rp in receipt_paths:
            rc_vr, out_vr, err_vr = _run_cli_captured(["verify-receipt", str(rp)])
            assert rc_vr == 0, f"verify-receipt failed on {rp.name}: {err_vr} / {out_vr}"
            vdoc = json.loads(out_vr)
            assert vdoc["ok"] is True

    assert egress_events == [], f"Unexpected outbound network calls attempted: {egress_events}"


def test_cli_reference_catches_10_of_10_bugs_and_passes_12_of_12_controls(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("CRUXIA_SIGNING_KEY_PATH", str(tmp_path / "key.json"))
    fixture_py = tmp_path / "phase0_cli_fixtures.py"
    fixture_py.write_text(
        "import torch.nn as nn\n"
        "from cruxia.oracle import CruxiaDifferentialOracle\n"
        "from cruxia.phase0_controls import CLEAN_3D_4D_5D_CONTROLS, PLANTED_SUBTLE_BUGS\n\n"
        "_ORACLE = CruxiaDifferentialOracle(device='cpu')\n\n"
        "class _FnWrap(nn.Module):\n"
        "    def __init__(self, fn):\n"
        "        super().__init__()\n"
        "        self._fn = fn\n"
        "    def forward(self, *args):\n"
        "        return self._fn(*args)\n\n"
        "for _i, (_cid, _mod, _con) in enumerate(CLEAN_3D_4D_5D_CONTROLS):\n"
        "    def _mk_clean(m=_mod, c=_con):\n"
        "        return lambda: (m, tuple(_ORACLE.make_inputs(c, 'test_shape', 101)))\n"
        "    globals()[f'clean_{_i:02d}'] = _mk_clean()\n\n"
        "for _j, (_bid, _rmod, _bfn, _con) in enumerate(PLANTED_SUBTLE_BUGS):\n"
        "    def _mk_bug(fn=_bfn, c=_con):\n"
        "        return lambda: (_FnWrap(fn), tuple(_ORACLE.make_inputs(c, 'test_shape', 101)))\n"
        "    def _mk_ref(rm=_rmod, c=_con):\n"
        "        return lambda: (rm, tuple(_ORACLE.make_inputs(c, 'test_shape', 101)))\n"
        "    globals()[f'bug_{_j:02d}'] = _mk_bug()\n"
        "    globals()[f'ref_{_j:02d}'] = _mk_ref()\n",
        encoding="utf-8",
    )

    # 1. All 12/12 clean controls pass WHOLE_MODULE_VERIFIED_12_OF_12 via CLI
    for i, (cid, _, _) in enumerate(CLEAN_3D_4D_5D_CONTROLS):
        rc, out, err = _run_cli_captured(["qualify", f"{fixture_py}:clean_{i:02d}"])
        assert rc == 0, f"Clean control {cid} failed CLI qualify: rc={rc}, err={err}, out={out}"
        doc = json.loads(out)
        assert doc["whole_module_verified"] is True, f"{cid} false-flagged: {doc}"
        assert doc["module_badge"] == "WHOLE_MODULE_VERIFIED_12_OF_12"
        assert verify_crux_receipt(doc)["ok"] is True

    # 2. All 10/10 planted bugs are caught via CLI `--reference` (`rc == 3`, `whole_module_verified == False`)
    for j, (bid, _, _, _) in enumerate(PLANTED_SUBTLE_BUGS):
        rc, out, err = _run_cli_captured(
            ["qualify", f"{fixture_py}:bug_{j:02d}", "--reference", f"{fixture_py}:ref_{j:02d}"]
        )
        assert rc == 3, f"Planted bug {bid} escaped CLI `--reference` (rc={rc}): {out}"
        doc = json.loads(out)
        assert doc["whole_module_verified"] is False
        assert doc["verified_12_of_12_fragment_count"] == 0
        assert verify_crux_receipt(doc)["ok"] is True

    # 3. Single-module mode (without `--reference`) NEVER crashes on any of the 10 bugs (including B07!)
    #    and intrinsically catches >= 8/10 bugs (stride B01/B02, div0 B04, detach B05, canary B06, inplace B07, overflow B09, NaN-mask B10)
    intrinsic_caught = 0
    for j, (bid, _, _, _) in enumerate(PLANTED_SUBTLE_BUGS):
        rc, out, err = _run_cli_captured(["qualify", f"{fixture_py}:bug_{j:02d}"])
        assert rc in (0, 3), f"Unexpected crash rc={rc} on {bid}: {err}"
        doc = json.loads(out)
        assert verify_crux_receipt(doc)["ok"] is True
        if rc == 3 and doc["whole_module_verified"] is False:
            intrinsic_caught += 1
    assert intrinsic_caught >= 8, f"Expected >= 8 intrinsic bugs caught without --reference, got {intrinsic_caught}"


def test_declarative_op_ast_allowlist_and_injection_rejection(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("CRUXIA_SIGNING_KEY_PATH", str(tmp_path / "key.json"))
    malicious_exprs = [
        "torch.load('/etc/passwd')",
        "torch.save(x, '/tmp/leak.pt')",
        "torch.hub.load('someone/repo', 'model')",
        "torch.jit.load('/tmp/jit.pt')",
        "torch.this_operator_does_not_exist(x)",
        "import os",
        "__import__('os').system('id')",
        "x.__class__.__mro__",
        "open('/etc/passwd')",
        "eval('x + 1')",
        "exec('import sys')",
        "os.system('id')",
        "sys.exit(0)",
        "subprocess.run(['id'])",
        "socket.socket()",
    ]
    for bad_expr in malicious_exprs:
        rc, _, err = _run_cli_captured(["qualify", "--declarative-op", bad_expr])
        assert rc == 2, f"Malicious declarative expression was NOT blocked with rc=2: {bad_expr!r}"
        assert "CRUXIA DECLARATIVE AST BLOCKED" in err

    # Valid declarative expressions pass 12/12
    for good_expr in (
        "F.scaled_dot_product_attention(q, k, v, is_causal=True)",
        "torch.tanh(x * 1.25) + y",
        "torch.einsum('bsd,df->bsf', x, w)",
    ):
        rc_ok, out_ok, err_ok = _run_cli_captured(["qualify", "--declarative-op", good_expr])
        assert rc_ok == 0, f"Valid expression {good_expr!r} failed: {err_ok}"
        doc = json.loads(out_ok)
        assert doc["whole_module_verified"] is True

    # Declarative expression with silent autograd detachment is caught (`rc == 3`)
    rc_det, out_det, _ = _run_cli_captured(["qualify", "--declarative-op", "x.detach() * 2.0 + y"])
    assert rc_det == 3
    assert json.loads(out_det)["whole_module_verified"] is False


def test_honest_hardware_provenance_and_cloud_synthesize_gate(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("CRUXIA_SIGNING_KEY_PATH", str(tmp_path / "key.json"))

    # `--cloud-synthesize` fails closed cleanly (`rc == 2`)
    rc_cs, _, err_cs = _run_cli_captured(
        ["compile", "--declarative-op", "torch.tanh(x)", "--cloud-synthesize"]
    )
    assert rc_cs == 2
    assert "Enterprise VPC license" in err_cs

    if not torch.cuda.is_available():
        for remote_chip in ("nvidia_sm90_hopper", "nvidia_sm100_blackwell", "amd_gfx942_mi300x", "aws_trn1_trn2_neuron"):
            rc_sim, out_sim, err_sim = _run_cli_captured(
                ["qualify", "--declarative-op", "torch.tanh(x) + y", "--silicon", remote_chip]
            )
            assert rc_sim == 0, err_sim
            doc = json.loads(out_sim)
            assert doc["target_silicon_contract"] == remote_chip
            assert doc["live_target_hardware_verified"] is False
            assert doc["executed_device"].startswith("host_cpu_") or doc["executed_device"] == "apple_mps"
            assert doc["silicon_id"] == doc["executed_device"]
            assert doc["silicon_id"] != remote_chip
            assert doc["module_badge"] == "WHOLE_MODULE_CONTRACT_SIMULATED_12_OF_12_HOST_CPU"
            for frag in doc["fragments"]:
                assert frag["reference_provenance"] == (
                    "Host-CPU Exact FP64 Contract Simulation (target accelerator not physically present)"
                )
                assert "On-Device Exact FP64 Reference" not in frag["reference_provenance"]


def test_ed25519_pure_python_fallback_and_tamper_rejection(tmp_path: Path, monkeypatch: Any) -> None:
    key_path = tmp_path / "signer.json"
    monkeypatch.setenv("CRUXIA_SIGNING_KEY_PATH", str(key_path))

    rec_path = tmp_path / "valid.crux.json"
    rc, out, err = _run_cli_captured(
        ["qualify", "--declarative-op", "F.silu(gate) * up", "--out-receipt", str(rec_path)]
    )
    assert rc == 0, err
    # stdout and disk receipt must be 100% byte-for-byte identical!
    disk_txt = rec_path.read_text(encoding="utf-8")
    assert disk_txt == out

    orig_doc = json.loads(disk_txt)
    # Verify via cryptography AND pure-Python RFC 8032 fallback
    assert verify_crux_receipt(orig_doc, force_pure_python=False)["ok"] is True
    assert verify_crux_receipt(orig_doc, force_pure_python=True)["ok"] is True

    # Cross-check pure-Python RFC 8032 key derivation & signing against official vector
    rfc_seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    rfc_pub = _ed25519_derive_pubkey(rfc_seed, force_pure_python=True)
    rfc_sig = _ed25519_sign_bytes(rfc_seed, b"cruxia.receipt.v2\x00test", force_pure_python=True)
    assert _ed25519_verify_bytes(rfc_pub, b"cruxia.receipt.v2\x00test", rfc_sig, force_pure_python=False)
    assert _ed25519_verify_bytes(rfc_pub, b"cruxia.receipt.v2\x00test", rfc_sig, force_pure_python=True)

    # Pinning matching `--pubkey` succeeds; wrong `--pubkey` fails (`rc == 1`)
    pub_b64 = orig_doc["signature"]["public_key"]
    rc_pin_ok, _, _ = _run_cli_captured(["verify-receipt", str(rec_path), "--pubkey", pub_b64])
    assert rc_pin_ok == 0

    wrong_pub_b64 = b64u_encode(rfc_pub)
    rc_pin_bad, _, _ = _run_cli_captured(["verify-receipt", str(rec_path), "--pubkey", wrong_pub_b64])
    assert rc_pin_bad == 1

    # Tamper 1: Mutate body (`module_name`) without updating hash/sig -> exit 1
    t1 = json.loads(disk_txt)
    t1["module_name"] = "TamperedModule"
    p1 = tmp_path / "t1.crux.json"
    p1.write_text(json.dumps(t1), encoding="utf-8")
    assert _run_cli_captured(["verify-receipt", str(p1)])[0] == 1

    # Tamper 2: Forge `silicon_id` to `nvidia_sm100_blackwell` AND recompute `receipt_canon_v2_sha256` (C2-08 attack!) -> exit 1
    t2 = json.loads(disk_txt)
    t2["silicon_id"] = "nvidia_sm100_blackwell"
    t2["live_target_hardware_verified"] = True
    unsigned_t2 = {k: v for k, v in t2.items() if k not in ("receipt_canon_v2_sha256", "signature")}
    forged_sha = sha256_hex(canonical_crux_v2_bytes(unsigned_t2))
    t2["receipt_canon_v2_sha256"] = forged_sha
    t2["signature"]["signed_digest_sha256"] = forged_sha
    p2 = tmp_path / "t2_forged_blackwell.crux.json"
    p2.write_text(json.dumps(t2), encoding="utf-8")
    assert _run_cli_captured(["verify-receipt", str(p2)])[0] == 1

    # Tamper 3: 1-byte flip inside `signature.value` -> exit 1
    t3 = json.loads(disk_txt)
    sig_val = t3["signature"]["value"]
    flipped_char = "A" if sig_val[0] != "A" else "B"
    t3["signature"]["value"] = flipped_char + sig_val[1:]
    p3 = tmp_path / "t3_bad_sig.crux.json"
    p3.write_text(json.dumps(t3), encoding="utf-8")
    assert _run_cli_captured(["verify-receipt", str(p3)])[0] == 1

    # Tamper 4: 1-byte flip in last character of `signature.value` (trailing base64url bits!) -> exit 1
    t4 = json.loads(disk_txt)
    last_ch = sig_val[-1]
    alt_last = "A" if last_ch != "A" else "B"
    t4["signature"]["value"] = sig_val[:-1] + alt_last
    p4 = tmp_path / "t4_trailing_bit_sig.crux.json"
    p4.write_text(json.dumps(t4), encoding="utf-8")
    assert _run_cli_captured(["verify-receipt", str(p4)])[0] == 1

    # Tamper 5: Strip `signature` object -> exit 1
    t5 = json.loads(disk_txt)
    del t5["signature"]
    p5 = tmp_path / "t5_unsigned.crux.json"
    p5.write_text(json.dumps(t5), encoding="utf-8")
    assert _run_cli_captured(["verify-receipt", str(p5)])[0] == 1


def test_offline_ease_tiers_and_token_activation_zero_egress(tmp_path: Path, monkeypatch: Any) -> None:
    import socket

    def _deny_socket(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_EGRESS_FORBIDDEN_IN_TIERS_AND_ACTIVATE")

    monkeypatch.setattr(socket, "socket", _deny_socket)
    monkeypatch.setattr(socket, "create_connection", _deny_socket)

    rc_t, out_t, err_t = _run_cli_captured(["tiers"])
    assert rc_t == 0, err_t
    assert "Level 0" in out_t and "Level 2" in out_t and "CRUXIA_NO_TELEMETRY=1" in out_t
    for bad_tok in ("$24,500", "$9,500", "$4,900", "5%"):
        assert bad_tok not in out_t

    rc_tj, out_tj, err_tj = _run_cli_captured(["tiers", "--json", "--ease", "1"])
    assert rc_tj == 0, err_tj
    cat = json.loads(out_tj)
    assert cat["outbound_network_sockets"] == 0
    assert len(cat["ease_levels"]) == 1 and cat["ease_levels"][0]["level"] == 1

    # Tampered / invalid `crxlic2_` token fails closed offline (`rc == 1`)
    dest_lic = tmp_path / "fleet.crux-license.json"
    rc_bad, _, err_bad = _run_cli_captured(["activate", "crxlic2_eyJzY2hlbWEiOiJiYWQifQ", "--dest", str(dest_lic)])
    assert rc_bad == 1
    assert "CRUXIA ACTIVATE FAILED" in err_bad
    assert not dest_lic.exists()
