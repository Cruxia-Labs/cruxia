"""Fragment-Level `.crux` v2 Coverage Receipts & Offline Ed25519 Signing (`cruxia.receipts`).

Every module audit (`cruxia qualify`), compilation (`cruxia compile`), downcast (`cruxia downcast`),
and shader gate (`cruxia compile-shader`) emits a deterministic, Ed25519-signed `.crux` v2 receipt
(`CANON_VERSION = 2` canonical JSON + human-readable JSON):
  - Explicitly stamps every eager fallback or graph-break fragment `UNVERIFIED_EAGER`.
  - Records honest physical hardware provenance (`executed_device`, `target_silicon_contract`,
    `live_target_hardware_verified`) and never claims live remote GPU execution on a CPU/MPS host.
  - Signs `b"cruxia.receipt.v2\\x00" + bytes.fromhex(receipt_canon_v2_sha256)` using Ed25519
    (`cryptography` when installed, with a pure-Python RFC 8032 Ed25519 fallback for zero mandatory
    C dependencies) and verifies offline via `verify_crux_receipt` / `cruxia verify-receipt`.
"""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from .firewall import (
    FIREWALL_POLICY_STATEMENT,
    sanitize_receipt_value,
    sanitize_workspace_paths,
    scrub_secrets,
)
from .precision import resolve_hardware_provenance

RECEIPT_SIGNATURE_DOMAIN: str = "cruxia.receipt.v2"
_DOMAIN_PREFIX: bytes = b"cruxia.receipt.v2\x00"
_HEX64_CHARS: frozenset[str] = frozenset("0123456789abcdef")

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    from cryptography.hazmat.primitives.serialization import (
        Encoding as _CryptoEncoding,
        PublicFormat as _CryptoPublicFormat,
    )

    _HAS_CRYPTOGRAPHY = True
except Exception:
    Ed25519PrivateKey = None  # type: ignore[assignment]
    Ed25519PublicKey = None  # type: ignore[assignment]
    _CryptoEncoding = None  # type: ignore[assignment]
    _CryptoPublicFormat = None  # type: ignore[assignment]
    _HAS_CRYPTOGRAPHY = False


# ─────────────────────────────────────────────────────────────────────────────
# Pure-Python RFC 8032 Ed25519 Implementation (Zero-C-Dependency Fallback)
# ─────────────────────────────────────────────────────────────────────────────

_ED_P: int = (1 << 255) - 19
_ED_L: int = (1 << 252) + 27742317777372353535851937790883648493
_ED_D: int = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I: int = pow(2, (_ED_P - 1) // 4, _ED_P)


def _ed_recover_x(y: int, sign: int) -> Optional[int]:
    if y >= _ED_P:
        return None
    y2 = (y * y) % _ED_P
    x2 = ((y2 - 1) * pow((_ED_D * y2 + 1) % _ED_P, _ED_P - 2, _ED_P)) % _ED_P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_ED_P + 3) // 8, _ED_P)
    if (x * x - x2) % _ED_P != 0:
        x = (x * _ED_I) % _ED_P
    if (x * x - x2) % _ED_P != 0:
        return None
    if (x & 1) != sign:
        x = _ED_P - x
    return x


_BY: int = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P
_BX_RAW = _ed_recover_x(_BY, 0)
assert _BX_RAW is not None
_ED_BASE: tuple[int, int, int, int] = (_BX_RAW, _BY, 1, (_BX_RAW * _BY) % _ED_P)
_ED_ZERO: tuple[int, int, int, int] = (0, 1, 1, 0)


def _ed_add(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (t1 * 2 * _ED_D * t2) % _ED_P
    d = (z1 * 2 * z2) % _ED_P
    e = (b - a) % _ED_P
    f = (d - c) % _ED_P
    g = (d + c) % _ED_P
    h = (b + a) % _ED_P
    return ((e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P)


def _ed_scalarmult(pt: tuple[int, int, int, int], k: int) -> tuple[int, int, int, int]:
    res = _ED_ZERO
    cur = pt
    n = k
    while n > 0:
        if n & 1:
            res = _ed_add(res, cur)
        cur = _ed_add(cur, cur)
        n >>= 1
    return res


def _ed_encode_point(pt: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    zinv = pow(z, _ED_P - 2, _ED_P)
    xp = (x * zinv) % _ED_P
    yp = (y * zinv) % _ED_P
    raw = bytearray(yp.to_bytes(32, "little"))
    raw[31] |= (xp & 1) << 7
    return bytes(raw)


def _ed_decode_point(buf: bytes) -> Optional[tuple[int, int, int, int]]:
    if len(buf) != 32:
        return None
    y = int.from_bytes(buf, "little") & ((1 << 255) - 1)
    sign = (buf[31] >> 7) & 1
    x = _ed_recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _ED_P)


def _rfc8032_ed25519_pubkey(seed32: bytes) -> bytes:
    if len(seed32) != 32:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    h = bytearray(hashlib.sha512(seed32).digest())
    h[0] &= 248
    h[31] &= 127
    h[31] |= 64
    a = int.from_bytes(h[:32], "little")
    return _ed_encode_point(_ed_scalarmult(_ED_BASE, a))


def _rfc8032_ed25519_sign(seed32: bytes, msg: bytes) -> bytes:
    if len(seed32) != 32:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    h = bytearray(hashlib.sha512(seed32).digest())
    h[0] &= 248
    h[31] &= 127
    h[31] |= 64
    a = int.from_bytes(h[:32], "little")
    prefix = bytes(h[32:64])
    pub = _ed_encode_point(_ed_scalarmult(_ED_BASE, a))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % _ED_L
    r_bytes = _ed_encode_point(_ed_scalarmult(_ED_BASE, r))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + msg).digest(), "little") % _ED_L
    s = (r + k * a) % _ED_L
    return r_bytes + s.to_bytes(32, "little")


def _rfc8032_ed25519_verify(pub32: bytes, msg: bytes, sig64: bytes) -> bool:
    if len(pub32) != 32 or len(sig64) != 64:
        return False
    r_bytes = sig64[:32]
    s = int.from_bytes(sig64[32:], "little")
    if s >= _ED_L:
        return False
    a_pt = _ed_decode_point(pub32)
    r_pt = _ed_decode_point(r_bytes)
    if a_pt is None or r_pt is None:
        return False
    k = int.from_bytes(hashlib.sha512(r_bytes + pub32 + msg).digest(), "little") % _ED_L
    lhs = _ed_scalarmult(_ED_BASE, 8 * s)
    rhs = _ed_add(_ed_scalarmult(r_pt, 8), _ed_scalarmult(a_pt, 8 * k))
    return _ed_encode_point(lhs) == _ed_encode_point(rhs)


def b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64u_decode_strict(text: str, expected_len: int) -> bytes:
    if not isinstance(text, str) or "=" in text or not text:
        raise ValueError("Invalid unpadded base64url string")
    pad_len = (-len(text)) % 4
    if pad_len == 3:
        raise ValueError("Invalid base64url length")
    raw = base64.urlsafe_b64decode((text + ("=" * pad_len)).encode("ascii"))
    if len(raw) != expected_len:
        raise ValueError(f"Expected {expected_len} decoded bytes, got {len(raw)}")
    # Enforce canonical bit encoding (reject malleable unused trailing base64url bits)
    if b64u_encode(raw) != text:
        raise ValueError("Non-canonical trailing bits in base64url token")
    return raw


def _ed25519_derive_pubkey(seed32: bytes, *, force_pure_python: bool = False) -> bytes:
    if _HAS_CRYPTOGRAPHY and not force_pure_python:
        priv = Ed25519PrivateKey.from_private_bytes(seed32)
        return priv.public_key().public_bytes(_CryptoEncoding.Raw, _CryptoPublicFormat.Raw)
    return _rfc8032_ed25519_pubkey(seed32)


def _ed25519_sign_bytes(seed32: bytes, msg: bytes, *, force_pure_python: bool = False) -> bytes:
    if _HAS_CRYPTOGRAPHY and not force_pure_python:
        priv = Ed25519PrivateKey.from_private_bytes(seed32)
        return priv.sign(msg)
    return _rfc8032_ed25519_sign(seed32, msg)


def _ed25519_verify_bytes(pub32: bytes, msg: bytes, sig64: bytes, *, force_pure_python: bool = False) -> bool:
    if _HAS_CRYPTOGRAPHY and not force_pure_python:
        try:
            pub = Ed25519PublicKey.from_public_bytes(pub32)
            pub.verify(sig64, msg)
            return True
        except Exception:
            return False
    return _rfc8032_ed25519_verify(pub32, msg, sig64)


_EPHEMERAL_FALLBACK_SEED: Optional[bytes] = None


def load_or_create_operator_signing_key(
    key_path: Optional[Path | str] = None,
) -> tuple[bytes, bytes, str]:
    """Load or generate a 32-byte Ed25519 local operator signing key (`(seed32, pub32, key_tier)`)."""
    global _EPHEMERAL_FALLBACK_SEED

    env_path = os.environ.get("CRUXIA_SIGNING_KEY_PATH", "").strip()
    target: Optional[Path]
    if key_path is not None:
        target = Path(key_path).expanduser()
    elif env_path:
        target = Path(env_path).expanduser()
    else:
        try:
            target = Path.home() / ".cruxia" / "local_operator_ed25519.json"
        except Exception:
            target = None

    if target is not None:
        try:
            if target.is_file():
                doc = json.loads(target.read_text(encoding="utf-8"))
                seed32 = b64u_decode_strict(str(doc["seed_b64u"]), 32)
                key_tier = str(doc.get("key_tier") or "local_operator")
                pub32 = _ed25519_derive_pubkey(seed32)
                return seed32, pub32, key_tier

            seed32 = os.urandom(32)
            pub32 = _ed25519_derive_pubkey(seed32)
            key_tier = "local_operator"
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema": "cruxia.ed25519-key/v1",
                "key_tier": key_tier,
                "seed_b64u": b64u_encode(seed32),
                "public_key_b64u": b64u_encode(pub32),
                "public_key_sha256_16": sha256_hex(pub32)[:16],
                "created_utc": _utc_now(),
            }
            tmp_p = target.parent / f".{target.name}.{os.getpid()}.tmp"
            fd = os.open(str(tmp_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            finally:
                os.close(fd)
            os.replace(str(tmp_p), str(target))
            return seed32, pub32, key_tier
        except Exception:
            pass

    if _EPHEMERAL_FALLBACK_SEED is None:
        _EPHEMERAL_FALLBACK_SEED = os.urandom(32)
    pub32 = _ed25519_derive_pubkey(_EPHEMERAL_FALLBACK_SEED)
    return _EPHEMERAL_FALLBACK_SEED, pub32, "local_operator"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_crux_v2_bytes(obj: Any) -> bytes:
    """Deterministic `CANON_VERSION = 2` canonical serializer (no floats permitted in v2 canonical payloads)."""

    def _sanitize_for_v2(val: Any) -> Any:
        if val is None or isinstance(val, (bool, int)):
            return val
        if isinstance(val, str):
            return scrub_secrets(sanitize_workspace_paths(val))
        if isinstance(val, float):
            return f"{val:.8f}"
        if isinstance(val, (list, tuple)):
            return [_sanitize_for_v2(x) for x in val]
        if isinstance(val, dict):
            return {str(k): _sanitize_for_v2(val[k]) for k in sorted(val.keys(), key=lambda x: str(x))}
        return scrub_secrets(sanitize_workspace_paths(str(val)))

    clean = _sanitize_for_v2(obj)
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return raw.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def finalize_and_sign_receipt(
    body: dict[str, Any],
    *,
    signing_key_path: Optional[Path | str] = None,
    force_pure_python: bool = False,
) -> dict[str, Any]:
    """Sanitize, compute `receipt_canon_v2_sha256`, and attach offline Ed25519 `signature`.

    Never mutate the returned dict afterwards so stdout JSON and `--out-receipt` disk JSON stay 100% identical.
    """
    unsigned = {
        k: v
        for k, v in body.items()
        if k not in ("receipt_canon_v2_sha256", "signature")
    }
    clean_body: dict[str, Any] = sanitize_receipt_value(unsigned)
    canon_sha = sha256_hex(canonical_crux_v2_bytes(clean_body))
    seed32, pub32, key_tier = load_or_create_operator_signing_key(signing_key_path)
    msg = _DOMAIN_PREFIX + bytes.fromhex(canon_sha)
    sig64 = _ed25519_sign_bytes(seed32, msg, force_pure_python=force_pure_python)

    signed_doc = dict(clean_body)
    signed_doc["receipt_canon_v2_sha256"] = canon_sha
    signed_doc["signature"] = {
        "algorithm": "Ed25519",
        "domain": RECEIPT_SIGNATURE_DOMAIN,
        "key_tier": key_tier,
        "public_key": b64u_encode(pub32),
        "public_key_sha256_16": sha256_hex(pub32)[:16],
        "signed_digest_sha256": canon_sha,
        "value": b64u_encode(sig64),
    }
    return signed_doc


def verify_crux_receipt(
    receipt: dict[str, Any],
    *,
    expected_pubkey: Optional[str] = None,
    force_pure_python: bool = False,
) -> dict[str, Any]:
    """Verify a `.crux` v2 receipt's canonical SHA-256 digest and Ed25519 signature offline."""
    if not isinstance(receipt, dict):
        return {"ok": False, "error": "Receipt root must be a JSON object"}
    if receipt.get("canon_version") != 2:
        return {"ok": False, "error": f"Unsupported canon_version: {receipt.get('canon_version')!r}"}

    claimed_sha = receipt.get("receipt_canon_v2_sha256")
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64 or any(c not in _HEX64_CHARS for c in claimed_sha):
        return {"ok": False, "error": "Missing or invalid 64-char hex receipt_canon_v2_sha256"}

    sig_obj = receipt.get("signature")
    if not isinstance(sig_obj, dict):
        return {"ok": False, "error": "Missing Ed25519 signature object"}
    if sig_obj.get("algorithm") != "Ed25519":
        return {"ok": False, "error": f"Unsupported signature algorithm: {sig_obj.get('algorithm')!r}"}
    if sig_obj.get("domain") != RECEIPT_SIGNATURE_DOMAIN:
        return {"ok": False, "error": f"Invalid signature domain: {sig_obj.get('domain')!r}"}

    try:
        pub32 = b64u_decode_strict(str(sig_obj.get("public_key", "")), 32)
        sig64 = b64u_decode_strict(str(sig_obj.get("value", "")), 64)
    except Exception as exc:
        return {"ok": False, "error": f"Malformed base64url key or signature: {exc}"}

    pub_fp16 = sha256_hex(pub32)[:16]
    if sig_obj.get("public_key_sha256_16") != pub_fp16:
        return {
            "ok": False,
            "error": f"Public key fingerprint mismatch: {sig_obj.get('public_key_sha256_16')!r} != {pub_fp16!r}",
        }

    if expected_pubkey:
        pin = expected_pubkey.strip()
        if len(pin) == 16 and all(c in _HEX64_CHARS for c in pin.lower()):
            if pub_fp16 != pin.lower():
                return {"ok": False, "error": f"Signer fingerprint {pub_fp16} does not match pinned {pin.lower()}"}
        elif len(pin) == 64 and all(c in _HEX64_CHARS for c in pin.lower()):
            if pub32.hex() != pin.lower():
                return {"ok": False, "error": "Signer public key hex does not match pinned key"}
        else:
            try:
                pin_bytes = b64u_decode_strict(pin, 32)
            except Exception as exc:
                return {"ok": False, "error": f"Invalid --pubkey pin format: {exc}"}
            if pub32 != pin_bytes:
                return {"ok": False, "error": "Signer public key does not match pinned --pubkey"}

    unsigned = {
        k: v
        for k, v in receipt.items()
        if k not in ("receipt_canon_v2_sha256", "signature")
    }
    # Reject raw host user paths that differ from canonical sanitized representation
    if sanitize_receipt_value(unsigned) != unsigned:
        return {"ok": False, "error": "Unsanitized host path or secret detected in receipt body"}

    recomputed_sha = sha256_hex(canonical_crux_v2_bytes(unsigned))
    if recomputed_sha != claimed_sha:
        return {
            "ok": False,
            "error": f"Canonical SHA-256 mismatch: recomputed {recomputed_sha} != claimed {claimed_sha}",
        }
    if sig_obj.get("signed_digest_sha256") != recomputed_sha:
        return {
            "ok": False,
            "error": f"signed_digest_sha256 {sig_obj.get('signed_digest_sha256')!r} != canonical digest {recomputed_sha}",
        }

    msg = _DOMAIN_PREFIX + bytes.fromhex(recomputed_sha)
    if not _ed25519_verify_bytes(pub32, msg, sig64, force_pure_python=force_pure_python):
        return {"ok": False, "error": "Ed25519 cryptographic signature verification failed"}

    # If a suite receipt embeds sub-receipts, verify each sub-receipt offline as well
    sub_receipts = unsigned.get("receipts")
    if isinstance(sub_receipts, dict):
        for sub_name, sub_doc in sub_receipts.items():
            if isinstance(sub_doc, dict) and "signature" in sub_doc:
                sub_res = verify_crux_receipt(
                    sub_doc,
                    expected_pubkey=expected_pubkey,
                    force_pure_python=force_pure_python,
                )
                if not sub_res.get("ok"):
                    return {"ok": False, "error": f"Embedded receipt `{sub_name}` failed: {sub_res.get('error')}"}

    return {
        "ok": True,
        "schema": str(receipt.get("schema", "")),
        "canon_version": 2,
        "receipt_canon_v2_sha256": recomputed_sha,
        "signature_algorithm": "Ed25519",
        "signature_domain": RECEIPT_SIGNATURE_DOMAIN,
        "key_tier": str(sig_obj.get("key_tier", "")),
        "public_key": b64u_encode(pub32),
        "public_key_sha256_16": pub_fp16,
        "executed_device": str(receipt.get("executed_device", "")),
        "target_silicon_contract": str(receipt.get("target_silicon_contract", "")),
        "live_target_hardware_verified": receipt.get("live_target_hardware_verified"),
    }


@dataclass(frozen=True)
class FragmentCoverageEntry:
    fragment_id: str
    fragment_kind: str  # "COMPILABLE_SUBGRAPH" | "GRAPH_BREAK_EAGER" | "DISTRIBUTED_COLLECTIVE_BOUNDARY" | "MODULE_DIFFERENTIAL_GATE"
    verification_status: str  # "VERIFIED_12_OF_12" | "UNVERIFIED_EAGER" | "VERIFICATION_FAILED" | "UNSUPPORTED_DTYPE" | "INCONCLUSIVE_TIMEOUT"
    gates_passed: int
    gates_total: int
    runtime_ms: float
    op_summary: str
    silicon_id: str
    reference_provenance: str
    fallback_or_break_reason: str = ""
    fwd_max_err_vs_fp64: float = 0.0
    bwd_max_err_vs_fp64: float = 0.0
    compiled_kernel_sha256: str = ""


def build_module_coverage_receipt(
    *,
    module_name: str,
    mode: str,  # "qualify" | "compile"
    silicon_id: str,
    fragments: Sequence[FragmentCoverageEntry],
    total_module_runtime_ms: Optional[float] = None,
    telemetry_enabled: bool = False,
    extra_metadata: Optional[dict[str, Any]] = None,
    cli_command: Optional[str] = None,
    executed_device: Optional[str] = None,
    target_silicon_contract: Optional[str] = None,
    live_target_hardware_verified: Optional[bool] = None,
    compiled_artifact_file: str = "",
    compiled_artifact_sha256: str = "",
    signing_key_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Construct and Ed25519-sign a fragment-level `.crux` v2 coverage receipt."""
    if executed_device is None or target_silicon_contract is None or live_target_hardware_verified is None:
        hw = resolve_hardware_provenance(silicon_id)
        exec_dev = executed_device or hw["executed_device"]
        tgt_contract = target_silicon_contract or hw["target_silicon_contract"]
        live_hw = hw["live_target_hardware_verified"] if live_target_hardware_verified is None else bool(live_target_hardware_verified)
        eff_silicon_id = hw["effective_silicon_id"] if not live_hw else str(silicon_id)
    else:
        exec_dev = str(executed_device)
        tgt_contract = str(target_silicon_contract)
        live_hw = bool(live_target_hardware_verified)
        eff_silicon_id = tgt_contract if live_hw else exec_dev

    frag_dicts = [asdict(f) for f in fragments]
    sum_frag_ms = sum(max(0.0, float(f.runtime_ms)) for f in fragments)
    verified_ms = sum(
        max(0.0, float(f.runtime_ms))
        for f in fragments
        if f.verification_status == "VERIFIED_12_OF_12" and f.gates_passed == 12
    )
    unverified_frags = [f for f in fragments if not (f.verification_status == "VERIFIED_12_OF_12" and f.gates_passed == 12)]
    verified_frags = [f for f in fragments if f.verification_status == "VERIFIED_12_OF_12" and f.gates_passed == 12]

    if len(unverified_frags) > 0 and total_module_runtime_ms is not None and total_module_runtime_ms > sum_frag_ms:
        effective_total_ms = float(total_module_runtime_ms)
    else:
        effective_total_ms = sum_frag_ms

    unverified_ms = max(0.0, effective_total_ms - verified_ms)
    if effective_total_ms > 0.0:
        pct_verified = round(100.0 * verified_ms / effective_total_ms, 2)
    else:
        pct_verified = 100.0 if (len(verified_frags) > 0 and len(unverified_frags) == 0) else 0.0

    # Strict rule: NEVER mask any eager fallback or graph break behind a whole-module verified badge,
    # and NEVER claim live remote Hopper/Blackwell/MI300X verification occurred on a CPU/MPS host!
    whole_module_verified = bool(len(verified_frags) > 0 and len(unverified_frags) == 0)
    any_hard_failure = any(f.verification_status == "VERIFICATION_FAILED" for f in fragments)

    if whole_module_verified:
        module_badge = (
            "WHOLE_MODULE_VERIFIED_12_OF_12"
            if live_hw
            else "WHOLE_MODULE_CONTRACT_SIMULATED_12_OF_12_HOST_CPU"
        )
    elif any_hard_failure and len(verified_frags) == 0:
        module_badge = "UNVERIFIED_EAGER"
    elif len(verified_frags) > 0 and not any_hard_failure:
        module_badge = (
            "PARTIAL_FRAGMENT_VERIFIED_WITH_UNVERIFIED_EAGER_BREAKS"
            if live_hw
            else "PARTIAL_FRAGMENT_CONTRACT_SIMULATED_WITH_UNVERIFIED_EAGER_BREAKS"
        )
    else:
        module_badge = "UNVERIFIED_EAGER"

    body: dict[str, Any] = {
        "schema": "cruxia.fragment-coverage-receipt/v2",
        "canon_version": 2,
        "created_utc": _utc_now(),
        "module_name": str(module_name),
        "mode": str(mode),
        "cli_command": str(cli_command or mode),
        "silicon_id": str(eff_silicon_id),
        "executed_device": exec_dev,
        "target_silicon_contract": tgt_contract,
        "live_target_hardware_verified": live_hw,
        "telemetry_enabled": bool(telemetry_enabled),
        "ip_firewall_policy": FIREWALL_POLICY_STATEMENT,
        "module_badge": module_badge,
        "whole_module_verified": whole_module_verified,
        "total_fragment_count": len(fragments),
        "verified_12_of_12_fragment_count": len(verified_frags),
        "unverified_eager_fragment_count": len(unverified_frags),
        "verified_runtime_ms": round(verified_ms, 5),
        "unverified_eager_runtime_ms": round(unverified_ms, 5),
        "total_module_runtime_ms": round(effective_total_ms, 5),
        "pct_module_runtime_verified": pct_verified,
        "pct_module_runtime_verified_bps": int(round(pct_verified * 100)),
        "compiled_artifact_file": str(compiled_artifact_file or ""),
        "compiled_artifact_sha256": str(compiled_artifact_sha256 or ""),
        "fragments": frag_dicts,
        "metadata": extra_metadata or {},
    }
    return finalize_and_sign_receipt(body, signing_key_path=signing_key_path)


def format_receipt_json(receipt: dict[str, Any]) -> str:
    """Render an already-signed `.crux` v2 receipt to deterministic JSON without mutating any field."""
    return json.dumps(receipt, indent=2, sort_keys=True) + "\n"


def write_coverage_receipt(receipt: dict[str, Any], out_path: Path | str) -> Path:
    path = Path(out_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_receipt_json(receipt), encoding="utf-8")
    return path
