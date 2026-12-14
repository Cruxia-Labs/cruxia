"""T3 Day-0 Permanent IP & Weight-Training Firewall (`$0`, Zero Exceptions).

Enforces in code and schema:
  1. `--no-telemetry` (`telemetry_enabled=False`) is the strict default for all CLI/SDK runs.
  2. Signed trajectory archival for internal model weight training accepts ONLY:
       - `provenance == "cruxia_internal_t1_t2"` (Cruxia-owned internal multi-silicon sweeps), OR
       - `provenance == "permissive_public_oss"` with an allowlisted permissive SPDX license
         (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `BSD-2-Clause`, `ISC`, `0BSD`), a public repository URL,
         and an immutable 40-hex commit SHA.
  3. 100% of external T4 trial submissions, concierge vouchers, and customer-VPC runs are
     PERMANENTLY HARD-BLOCKED from trajectory archival — even when `user_opt_in=True`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
import re
from typing import Any, Optional

CRUXIA_NO_TELEMETRY: str = "1"
os.environ.setdefault("CRUXIA_NO_TELEMETRY", CRUXIA_NO_TELEMETRY)

DEFAULT_NO_TELEMETRY: bool = True
FIREWALL_POLICY_STATEMENT: str = "Zero Customer or Trial Code Ever Trains Our Weights"

PERMISSIVE_SPDX_ALLOWLIST: frozenset[str] = frozenset({
    "Apache-2.0",
    "MIT",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "ISC",
    "0BSD",
})

HARD_BLOCKED_PROVENANCES: frozenset[str] = frozenset({
    "customer_vpc",
    "t4_external_trial",
    "t4_sandbox",
    "concierge_voucher",
    "external_user",
    "proprietary",
    "unknown",
    "",
})

ALLOWED_PUBLIC_OSS_PREFIXES: tuple[str, ...] = (
    "https://github.com/",
    "https://huggingface.co/",
    "https://gitlab.com/",
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_HOST_USER_PATH_RE = re.compile(r"/(?:Users|home|Volumes)/[A-Za-z0-9_.-]+/")
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_-])sk-or-v1-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?<![A-Za-z0-9_-])sk-(?:proj-|live-|test-)[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9]{24,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9_-])ak-[A-Za-z0-9]{20,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9_-])as-[A-Za-z0-9]{20,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9_-])gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{16,}", re.IGNORECASE),
)


class IPFirewallViolationError(PermissionError):
    """Raised whenever customer, trial, or unverified-license code attempts trajectory archival."""


def scrub_secrets(text: str) -> str:
    """Redact any API key, bearer token, or secret token before logging or serialization."""
    if not text:
        return text
    out = str(text)
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED_SECRET]", out)
    return out


def sanitize_workspace_paths(text: str) -> str:
    """Replace host user home/volume path prefixes with portable `workspace://` URIs."""
    if not text:
        return text
    return _HOST_USER_PATH_RE.sub("workspace://", str(text))


def sanitize_receipt_value(val: Any) -> Any:
    """Recursively scrub host user paths and secrets from strings inside receipt structures."""
    if isinstance(val, str):
        return scrub_secrets(sanitize_workspace_paths(val))
    if isinstance(val, list):
        return [sanitize_receipt_value(x) for x in val]
    if isinstance(val, tuple):
        return [sanitize_receipt_value(x) for x in val]
    if isinstance(val, dict):
        return {sanitize_receipt_value(str(k)): sanitize_receipt_value(v) for k, v in val.items()}
    return val


@dataclass(frozen=True)
class ProvenanceManifest:
    provenance: str  # "cruxia_internal_t1_t2" | "permissive_public_oss" | blocked external classes
    study_or_job_id: str
    spdx_license: str = ""
    oss_repo_url: str = ""
    oss_commit_sha: str = ""
    user_opt_in: bool = False

    def canonical_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def validate_trajectory_archival(
    manifest: Optional[ProvenanceManifest],
    *,
    telemetry_enabled: bool = False,
) -> dict[str, Any]:
    """Validate whether a run is legally and cryptographically permitted to emit training trajectories.

    Hard-blocks all external/customer/trial runs regardless of `user_opt_in` or `telemetry_enabled`.
    """
    if not telemetry_enabled:
        raise IPFirewallViolationError(
            "AIRGAPPED_NO_TELEMETRY_DEFAULT: Trajectory archival disabled (--no-telemetry is active)."
        )
    if manifest is None:
        raise IPFirewallViolationError(
            f"HARD_BLOCKED_MISSING_PROVENANCE: {FIREWALL_POLICY_STATEMENT}"
        )

    prov = (manifest.provenance or "").strip()
    if prov in HARD_BLOCKED_PROVENANCES:
        raise IPFirewallViolationError(
            f"HARD_BLOCKED_PROVENANCE({prov!r}, user_opt_in={manifest.user_opt_in}): "
            f"{FIREWALL_POLICY_STATEMENT}"
        )

    if prov == "cruxia_internal_t1_t2":
        if not manifest.study_or_job_id.strip():
            raise IPFirewallViolationError("cruxia_internal_t1_t2 manifest requires non-empty study_or_job_id.")
        return {
            "archival_permitted": True,
            "provenance": prov,
            "policy": FIREWALL_POLICY_STATEMENT,
            "manifest_sha256": manifest.canonical_sha256(),
        }

    if prov == "permissive_public_oss":
        lic = (manifest.spdx_license or "").strip()
        url = (manifest.oss_repo_url or "").strip()
        sha = (manifest.oss_commit_sha or "").strip()
        if lic not in PERMISSIVE_SPDX_ALLOWLIST:
            raise IPFirewallViolationError(
                f"HARD_BLOCKED_NON_PERMISSIVE_LICENSE({lic!r}): Only {sorted(PERMISSIVE_SPDX_ALLOWLIST)} allowed."
            )
        if not any(url.startswith(pref) for pref in ALLOWED_PUBLIC_OSS_PREFIXES):
            raise IPFirewallViolationError(
                f"HARD_BLOCKED_UNVERIFIED_REPO_URL({url!r}): Must match public OSS host prefix."
            )
        if not _COMMIT_SHA_RE.match(sha):
            raise IPFirewallViolationError(
                f"HARD_BLOCKED_INVALID_COMMIT_SHA({sha!r}): Requires immutable 40-char git commit SHA."
            )
        return {
            "archival_permitted": True,
            "provenance": prov,
            "spdx_license": lic,
            "oss_repo_url": url,
            "oss_commit_sha": sha.lower(),
            "policy": FIREWALL_POLICY_STATEMENT,
            "manifest_sha256": manifest.canonical_sha256(),
        }

    raise IPFirewallViolationError(
        f"HARD_BLOCKED_UNRECOGNIZED_PROVENANCE({prov!r}): {FIREWALL_POLICY_STATEMENT}"
    )
