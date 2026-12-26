"""Offline 4-Level Integration Ease Catalog & Ed25519 Fleet Token Activator (`0` network calls).

Provides:
  - `EASE_LADDER_LEVELS`: 4-level adoption catalog stratified by integration effort (45s free 1-GPU ->
    60s offline Ed25519 token -> 0-code 24h synthetic kernel receipt -> airgapped VPC wheelhouse).
  - `format_ease_ladder_table()`: Deadpan plain-text summary for SSH terminals and multi-GPU gate hints.
  - `activate_offline_fleet_token()`: Verifies a `crxlic2_...` token or `.crux-license.json` file 100%
    offline against the pinned Cruxia Fleet Root Ed25519 public key (`cdc1a38f302af31c`) and writes
    `~/.cruxia/fleet.crux-license.json` atomically with `0600` permissions.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from .receipts import (
    _ed25519_verify_bytes,
    b64u_decode_strict,
    canonical_crux_v2_bytes,
    sha256_hex,
)

FLEET_ROOT_PUBKEY_HEX = "c3330335a94ab06c37be36b6c8adc44b0b5830eed7b714a80b2913a6f6fa4767"
FLEET_ROOT_KEY_ID = "cdc1a38f302af31c"
FLEET_LICENSE_DOMAIN = "cruxia.fleet.license.v2"
_FLEET_DOMAIN_PREFIX = b"cruxia.fleet.license.v2\x00"

PRICING_URL = "https://cruxia.ai/pricing/"
PRICING_JSON_URL = "https://cruxia.ai/pricing.json"
SBOM_URL = "https://cruxia.ai/downloads/cruxia-runtime-0.2.1.sbom.cdx.json"

EASE_LADDER_LEVELS: list[dict[str, Any]] = [
    {
        "level": 0,
        "id": "LEVEL_0_INSTANT_LOCAL_FREE",
        "effort": "45s · 0 login, 0 card, 0 key",
        "scope": "1 GPU forever ($0) or 90-day 16-GPU .edu research key ($0)",
        "command": 'pip install "cruxia[runtime]==0.2.1" && CRUXIA_NO_TELEMETRY=1 cruxia license-status',
        "url": "https://cruxia.ai/pricing/?ease=0",
    },
    {
        "level": 1,
        "id": "LEVEL_1_ENV_VAR_SELF_SERVE_KEY",
        "effort": "60s · 1 token, 0 network sockets",
        "scope": "8 GPUs ($49 / 14d or $195 / 90d) · 32 GPUs ($950 / 90d) — 100% annual rollover",
        "command": "cruxia activate crxlic2_<TOKEN>  # or export CRUXIA_LICENSE_KEY=crxlic2_<TOKEN>",
        "url": "https://cruxia.ai/pricing/?ease=1",
    },
    {
        "level": 2,
        "id": "LEVEL_2_ZERO_CODE_24H_PROOF",
        "effort": "0 repo changes · 24h receipt or $0 upfront",
        "scope": "$250 refundable 24h synthetic kernel receipt · 5% Month-1 savings · $295 3D/Metal pack",
        "command": "cruxia verify-receipt kernel_l40s_vs_h100_parity.crux.json",
        "url": "https://cruxia.ai/pricing/?ease=2",
    },
    {
        "level": 3,
        "id": "LEVEL_3_CLOUD_IMAGE_AND_AIRGAPPED_VPC",
        "effort": "K8s Secret + CycloneDX 1.5 SBOM",
        "scope": "$495 Cloud 128-GPU cert · $4,900 / $9,500 64-GPU fleet · $24,500+ 256+ GPU VPC",
        "command": 'kubectl create secret generic cruxia-key --from-literal=CRUXIA_LICENSE_KEY="crxlic2_..."',
        "url": "https://cruxia.ai/pricing/?ease=3",
    },
]


def get_ease_catalog_dict(ease_filter: int | None = None) -> dict[str, Any]:
    levels = (
        [lvl for lvl in EASE_LADDER_LEVELS if int(lvl["level"]) == int(ease_filter)]
        if ease_filter is not None
        else list(EASE_LADDER_LEVELS)
    )
    return {
        "schema": "cruxia.offline-ease-catalog/v1",
        "telemetry_policy": "CRUXIA_NO_TELEMETRY=1",
        "outbound_network_sockets": 0,
        "pricing_url": PRICING_URL,
        "pricing_json_url": PRICING_JSON_URL,
        "cyclonedx_sbom_url": SBOM_URL,
        "rollover_policy": "100% of 14-day and 90-day passes credit toward Annual Fleet licenses within 90 days.",
        "refund_policy": "30-day 100% refund guarantee on < 1e-4 relative parity for in-scope graphs.",
        "ease_levels": levels,
    }


def format_ease_ladder_table(ease_filter: int | None = None) -> str:
    cat = get_ease_catalog_dict(ease_filter=ease_filter)
    lines = [
        "Cruxia Offline Adoption Ladder (CRUXIA_NO_TELEMETRY=1 · 0 network sockets):",
    ]
    for lvl in cat["ease_levels"]:
        lines.append(
            f"  [Level {lvl['level']}] {lvl['effort']} -> {lvl['scope']}\n"
            f"            cmd: {lvl['command']}\n"
            f"            url: {lvl['url']}"
        )
    lines.append(f"  SBOM & COTS Terms: {PRICING_URL} ({SBOM_URL})")
    return "\n".join(lines) + "\n"


def _parse_utc_iso(ts: str) -> datetime:
    clean = ts.strip()
    if clean.endswith("Z"):
        clean = clean[:-1] + "+00:00"
    dt = datetime.fromisoformat(clean)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def decode_token_or_file(token_or_path: str) -> dict[str, Any]:
    raw_in = token_or_path.strip()
    if not raw_in:
        raise ValueError("Empty license token or file path")

    if not raw_in.startswith("crxlic2_"):
        p = Path(raw_in).expanduser()
        if p.is_file():
            txt = p.read_text(encoding="utf-8").strip()
            if txt.startswith("crxlic2_"):
                raw_in = txt
            else:
                doc = json.loads(txt)
                if not isinstance(doc, dict):
                    raise ValueError("License JSON file must contain a JSON object")
                return doc

    if not raw_in.startswith("crxlic2_"):
        raise ValueError("Token must start with `crxlic2_` or point to an existing license file")

    b64_part = raw_in[len("crxlic2_") :]
    if "=" in b64_part or not b64_part:
        raise ValueError("Malformed unpadded base64url in `crxlic2_` token")
    pad = (-len(b64_part)) % 4
    if pad == 3:
        raise ValueError("Invalid base64url length in `crxlic2_` token")
    decoded = base64.urlsafe_b64decode((b64_part + ("=" * pad)).encode("ascii"))
    doc = json.loads(decoded.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("Decoded license payload must be a JSON object")
    return doc


def verify_fleet_token_offline(
    doc: dict[str, Any],
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Verify an Ed25519 fleet license dict 100% offline against the pinned Cruxia Fleet Root Public Key."""
    if doc.get("schema") != "cruxia.fleet-license/v2" or doc.get("canon_version") != 2:
        return {"ok": False, "error": "Unsupported license schema or canon_version"}
    if doc.get("signature_domain") != FLEET_LICENSE_DOMAIN:
        return {"ok": False, "error": "Invalid signature_domain"}

    pinned_pub = bytes.fromhex(FLEET_ROOT_PUBKEY_HEX)
    try:
        doc_pub = b64u_decode_strict(str(doc.get("issuer_pubkey_ed25519", "")), 32)
        sig64 = b64u_decode_strict(str(doc.get("signature_ed25519", "")), 64)
    except Exception as exc:
        return {"ok": False, "error": f"Malformed Ed25519 key or signature encoding: {exc}"}

    if doc_pub != pinned_pub or str(doc.get("issuer_key_id", "")) != FLEET_ROOT_KEY_ID:
        return {"ok": False, "error": "License issuer public key does not match pinned Cruxia Fleet Root Key"}

    claimed_sha = str(doc.get("license_canon_v2_sha256", ""))
    if len(claimed_sha) != 64:
        return {"ok": False, "error": "Missing or invalid license_canon_v2_sha256"}

    core = {
        k: v
        for k, v in doc.items()
        if k not in ("issuer_pubkey_ed25519", "license_canon_v2_sha256", "signature_domain", "signature_ed25519")
    }
    computed_sha = sha256_hex(canonical_crux_v2_bytes(core))
    if computed_sha != claimed_sha:
        return {"ok": False, "error": "Canonical SHA-256 digest mismatch (tampered license payload)"}

    msg = _FLEET_DOMAIN_PREFIX + bytes.fromhex(computed_sha)
    if not _ed25519_verify_bytes(pinned_pub, msg, sig64):
        return {"ok": False, "error": "Ed25519 signature verification failed"}

    ref_now = now_utc or datetime.now(timezone.utc)
    try:
        exp_dt = _parse_utc_iso(str(core["expires_utc"]))
    except Exception as exc:
        return {"ok": False, "error": f"Invalid expires_utc timestamp: {exc}"}
    if ref_now > exp_dt:
        return {"ok": False, "error": f"Fleet license expired at {core['expires_utc']}"}

    return {
        "ok": True,
        "license_id": str(core.get("license_id", "")),
        "customer_org": str(core.get("customer_org", "")),
        "tier": str(core.get("tier", "")),
        "max_gpus": int(core.get("max_gpus", 0)),
        "expires_utc": str(core.get("expires_utc", "")),
        "issuer_key_id": FLEET_ROOT_KEY_ID,
        "license_canon_v2_sha256": computed_sha,
    }


def activate_offline_fleet_token(
    token_or_path: str,
    *,
    dest_path: Path | None = None,
) -> dict[str, Any]:
    """Verify and store an offline Ed25519 license key at `~/.cruxia/fleet.crux-license.json` (`0600`)."""
    doc = decode_token_or_file(token_or_path)
    ver = verify_fleet_token_offline(doc)
    if not ver.get("ok"):
        return ver

    target = (dest_path or (Path.home() / ".cruxia" / "fleet.crux-license.json")).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass

    tmp_target = target.with_suffix(".tmp")
    tmp_target.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp_target, 0o600)
    except OSError:
        pass
    tmp_target.replace(target)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass

    ver["saved_license_file"] = str(target)
    ver["telemetry_policy"] = "CRUXIA_NO_TELEMETRY=1"
    return ver
