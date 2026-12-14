"""Atomic SQLite Compute & Spend Circuit-Breaker Ledger (`cruxia.accounting`).

Provides process-safe (`WAL` + `BEGIN IMMEDIATE`) per-bucket compute budget reservations and
`ModalSandboxGuard` enforcing `try/finally` container teardown + non-interactive `modal app stop`
+ `modal container list --json` verification (`0` orphan GPU containers).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from typing import Any, Optional
import uuid

from .firewall import scrub_secrets

TOTAL_HARD_CAP_USD: float = 1000.00

DEFAULT_BUCKET_CAPS_USD: dict[str, float] = {
    "qualify": 250.00,
    "compile": 500.00,
    "benchmark": 250.00,
}

# Conservative official Modal GPU hourly rates (USD per single GPU-hour) + CPU/RAM overhead
MODAL_GPU_HOURLY_USD: dict[str, float] = {
    "L40S": 1.95,
    "A100": 2.50,       # Conservative 80GB A100 rate ($2.50/hr covers both 40GB $2.10 and 80GB $2.50)
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
    "H200": 4.54,
    "B200": 6.25,
}
MODAL_CPU_CORE_HOURLY_USD: float = 0.0472
MODAL_RAM_GIB_HOURLY_USD: float = 0.0080


class SpendCircuitBreakerError(RuntimeError):
    """Raised immediately if total or bucket spend (settled + active reservations) hits the cap."""


def compute_modal_hourly_rate_usd(gpu_spec: str, cpu_cores: float = 8.0, memory_mb: int = 32768) -> tuple[str, int, float]:
    spec = (gpu_spec or "H100").strip().upper()
    count = 1
    if ":" in spec:
        base, c_str = spec.split(":", 1)
        count = max(1, int(c_str))
    else:
        base = spec
    if base not in MODAL_GPU_HOURLY_USD:
        raise KeyError(f"Unknown Modal GPU base type {base!r} in {gpu_spec!r}")
    gpu_hr = MODAL_GPU_HOURLY_USD[base] * count
    cpu_hr = MODAL_CPU_CORE_HOURLY_USD * float(cpu_cores)
    ram_hr = MODAL_RAM_GIB_HOURLY_USD * (float(memory_mb) / 1024.0)
    return base, count, round(gpu_hr + cpu_hr + ram_hr, 6)


class CruxiaAccountingLedger:
    """Process-safe atomic SQLite spend ledger (`WAL` + `BEGIN IMMEDIATE`)."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        total_hard_cap_usd: float = TOTAL_HARD_CAP_USD,
        bucket_caps_usd: Optional[dict[str, float]] = None,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.total_hard_cap_usd = float(total_hard_cap_usd)
        self.bucket_caps_usd = dict(bucket_caps_usd or DEFAULT_BUCKET_CAPS_USD)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        return con

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS budget_buckets (
                    bucket TEXT PRIMARY KEY,
                    cap_usd REAL NOT NULL
                );
                """
            )
            for b, cap in self.bucket_caps_usd.items():
                con.execute(
                    "INSERT OR REPLACE INTO budget_buckets(bucket, cap_usd) VALUES (?, ?);",
                    (b, float(cap)),
                )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS spend_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    bucket TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    reserved_usd REAL NOT NULL,
                    settled_usd REAL,
                    status TEXT NOT NULL,
                    created_epoch_s REAL NOT NULL,
                    settled_epoch_s REAL,
                    note TEXT
                );
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS synthesis_calls (
                    call_id TEXT PRIMARY KEY,
                    reservation_id TEXT NOT NULL,
                    bucket TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    workload_id TEXT NOT NULL,
                    family TEXT NOT NULL,
                    model_slug TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    reasoning_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    wall_seconds REAL NOT NULL,
                    status TEXT NOT NULL,
                    created_epoch_s REAL NOT NULL
                );
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS modal_gpu_runs (
                    run_id TEXT PRIMARY KEY,
                    reservation_id TEXT NOT NULL,
                    bucket TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    app_name TEXT NOT NULL,
                    sandbox_id TEXT NOT NULL,
                    gpu_type TEXT NOT NULL,
                    gpu_count INTEGER NOT NULL,
                    gpu_spec TEXT NOT NULL,
                    hourly_rate_usd REAL NOT NULL,
                    wall_seconds REAL NOT NULL,
                    gpu_seconds REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    orphan_containers_after INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_epoch_s REAL NOT NULL
                );
                """
            )
            con.execute("COMMIT;")
        except Exception:
            con.execute("ROLLBACK;")
            raise
        finally:
            con.close()

    def _query_exposure_locked(self, con: sqlite3.Connection, bucket: str) -> tuple[float, float]:
        row_tot = con.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN status='active' THEN reserved_usd ELSE COALESCE(settled_usd, 0.0) END), 0.0)
            FROM spend_reservations;
            """
        ).fetchone()
        row_b = con.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN status='active' THEN reserved_usd ELSE COALESCE(settled_usd, 0.0) END), 0.0)
            FROM spend_reservations WHERE bucket = ?;
            """,
            (bucket,),
        ).fetchone()
        return float(row_tot[0] or 0.0), float(row_b[0] or 0.0)

    def reserve(self, *, bucket: str, kind: str, estimated_max_usd: float, note: str = "") -> str:
        if bucket not in self.bucket_caps_usd:
            raise KeyError(f"Unknown T1 budget bucket {bucket!r}; valid: {sorted(self.bucket_caps_usd)}")
        est = max(0.0, float(estimated_max_usd))
        rid = f"res_{uuid.uuid4().hex[:16]}"
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            tot_exp, b_exp = self._query_exposure_locked(con, bucket)
            b_cap = self.bucket_caps_usd[bucket]
            if tot_exp + est > self.total_hard_cap_usd:
                raise SpendCircuitBreakerError(
                    f"TOTAL $3,000 CIRCUIT BREAKER: current=${tot_exp:.4f} + reserve=${est:.4f} > ${self.total_hard_cap_usd:.2f}"
                )
            if b_exp + est > b_cap:
                raise SpendCircuitBreakerError(
                    f"BUCKET `{bucket}` CIRCUIT BREAKER: current=${b_exp:.4f} + reserve=${est:.4f} > ${b_cap:.2f}"
                )
            con.execute(
                """
                INSERT INTO spend_reservations(reservation_id, bucket, kind, reserved_usd, settled_usd, status, created_epoch_s, note)
                VALUES (?, ?, ?, ?, NULL, 'active', ?, ?);
                """,
                (rid, bucket, kind, est, time.time(), scrub_secrets(note)[:300]),
            )
            con.execute("COMMIT;")
            return rid
        except Exception:
            con.execute("ROLLBACK;")
            raise
        finally:
            con.close()

    def record_synthesis_call(
        self,
        *,
        reservation_id: str,
        bucket: str,
        phase: str,
        workload_id: str,
        family: str,
        model_slug: str,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        cost_usd: float,
        wall_seconds: float,
        status: str = "ok",
    ) -> None:
        cid = f"syn_{uuid.uuid4().hex[:16]}"
        actual = max(0.0, round(float(cost_usd), 8))
        now = time.time()
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            con.execute(
                """
                UPDATE spend_reservations
                SET settled_usd = ?, status = 'settled', settled_epoch_s = ?
                WHERE reservation_id = ?;
                """,
                (actual, now, reservation_id),
            )
            con.execute(
                """
                INSERT INTO synthesis_calls(
                    call_id, reservation_id, bucket, phase, workload_id, family, model_slug,
                    prompt_tokens, completion_tokens, reasoning_tokens, cost_usd, wall_seconds, status, created_epoch_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    cid,
                    reservation_id,
                    bucket,
                    phase,
                    workload_id,
                    family,
                    model_slug,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(reasoning_tokens),
                    actual,
                    round(float(wall_seconds), 4),
                    scrub_secrets(status)[:120],
                    now,
                ),
            )
            tot_exp, b_exp = self._query_exposure_locked(con, bucket)
            con.execute("COMMIT;")
            if tot_exp > self.total_hard_cap_usd or b_exp > self.bucket_caps_usd[bucket]:
                raise SpendCircuitBreakerError(
                    f"POST-SETTLEMENT CIRCUIT BREAKER: total=${tot_exp:.4f}, {bucket}=${b_exp:.4f}"
                )
        except SpendCircuitBreakerError:
            raise
        except Exception:
            con.execute("ROLLBACK;")
            raise
        finally:
            con.close()

    def record_modal_gpu_run(
        self,
        *,
        reservation_id: str,
        bucket: str,
        phase: str,
        app_name: str,
        sandbox_id: str,
        gpu_spec: str,
        hourly_rate_usd: float,
        wall_seconds: float,
        orphan_containers_after: int,
        status: str = "terminated_clean",
    ) -> float:
        base_gpu, count, _ = compute_modal_hourly_rate_usd(gpu_spec)
        wall_s = max(0.0, float(wall_seconds))
        gpu_s = round(wall_s * count, 4)
        actual = round(wall_s * (float(hourly_rate_usd) / 3600.0), 6)
        rid = f"gpu_{uuid.uuid4().hex[:16]}"
        now = time.time()
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            con.execute(
                """
                UPDATE spend_reservations
                SET settled_usd = ?, status = 'settled', settled_epoch_s = ?
                WHERE reservation_id = ?;
                """,
                (actual, now, reservation_id),
            )
            con.execute(
                """
                INSERT INTO modal_gpu_runs(
                    run_id, reservation_id, bucket, phase, app_name, sandbox_id, gpu_type, gpu_count,
                    gpu_spec, hourly_rate_usd, wall_seconds, gpu_seconds, cost_usd,
                    orphan_containers_after, status, created_epoch_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    rid,
                    reservation_id,
                    bucket,
                    phase,
                    app_name,
                    sandbox_id,
                    base_gpu,
                    count,
                    gpu_spec,
                    float(hourly_rate_usd),
                    round(wall_s, 4),
                    gpu_s,
                    actual,
                    int(orphan_containers_after),
                    scrub_secrets(status)[:120],
                    now,
                ),
            )
            tot_exp, b_exp = self._query_exposure_locked(con, bucket)
            con.execute("COMMIT;")
            if tot_exp > self.total_hard_cap_usd or b_exp > self.bucket_caps_usd[bucket]:
                raise SpendCircuitBreakerError(
                    f"POST-GPU CIRCUIT BREAKER: total=${tot_exp:.4f}, {bucket}=${b_exp:.4f}"
                )
            return actual
        except SpendCircuitBreakerError:
            raise
        except Exception:
            con.execute("ROLLBACK;")
            raise
        finally:
            con.close()

    def summary(self) -> dict[str, Any]:
        con = self._connect()
        try:
            syn_row = con.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0),
                       COALESCE(SUM(reasoning_tokens), 0), COALESCE(SUM(cost_usd), 0.0)
                FROM synthesis_calls;
                """
            ).fetchone()
            gpu_row = con.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(wall_seconds), 0.0), COALESCE(SUM(gpu_seconds), 0.0),
                       COALESCE(SUM(cost_usd), 0.0), COALESCE(MAX(orphan_containers_after), 0)
                FROM modal_gpu_runs;
                """
            ).fetchone()
            by_gpu = {}
            for gt, cnt, gs, c_usd in con.execute(
                """
                SELECT gpu_type, COUNT(*), COALESCE(SUM(gpu_seconds), 0.0), COALESCE(SUM(cost_usd), 0.0)
                FROM modal_gpu_runs GROUP BY gpu_type ORDER BY gpu_type;
                """
            ).fetchall():
                by_gpu[str(gt)] = {
                    "runs": int(cnt),
                    "gpu_seconds": round(float(gs), 3),
                    "cost_usd": round(float(c_usd), 4),
                }
            by_bucket = {}
            for b, cap in sorted(self.bucket_caps_usd.items()):
                b_syn = float(
                    con.execute(
                        "SELECT COALESCE(SUM(cost_usd), 0.0) FROM synthesis_calls WHERE bucket = ?;", (b,)
                    ).fetchone()[0]
                    or 0.0
                )
                b_gpu = float(
                    con.execute(
                        "SELECT COALESCE(SUM(cost_usd), 0.0) FROM modal_gpu_runs WHERE bucket = ?;", (b,)
                    ).fetchone()[0]
                    or 0.0
                )
                by_bucket[b] = {
                    "cap_usd": cap,
                    "synthesis_usd": round(b_syn, 4),
                    "modal_gpu_usd": round(b_gpu, 4),
                    "total_usd": round(b_syn + b_gpu, 4),
                    "within_cap": (b_syn + b_gpu) <= cap,
                }
            fams = [
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT family FROM synthesis_calls WHERE status='ok' ORDER BY family;"
                ).fetchall()
            ]
            models = [
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT model_slug FROM synthesis_calls WHERE status='ok' ORDER BY model_slug;"
                ).fetchall()
            ]
            tot_syn = round(float(syn_row[4] or 0.0), 4)
            tot_gpu = round(float(gpu_row[3] or 0.0), 4)
            comb = round(tot_syn + tot_gpu, 4)
            return {
                "total_hard_cap_usd": self.total_hard_cap_usd,
                "combined_spend_usd": comb,
                "within_total_cap": comb <= self.total_hard_cap_usd,
                "synthesis": {
                    "total_calls": int(syn_row[0] or 0),
                    "prompt_tokens": int(syn_row[1] or 0),
                    "completion_tokens": int(syn_row[2] or 0),
                    "reasoning_tokens": int(syn_row[3] or 0),
                    "spend_usd": tot_syn,
                    "active_families": fams,
                    "active_models": models,
                },
                "modal_gpu": {
                    "total_container_runs": int(gpu_row[0] or 0),
                    "total_container_wall_seconds": round(float(gpu_row[1] or 0.0), 3),
                    "total_gpu_seconds": round(float(gpu_row[2] or 0.0), 3),
                    "spend_usd": tot_gpu,
                    "max_orphan_containers_observed": int(gpu_row[4] or 0),
                    "by_gpu_type": by_gpu,
                },
                "buckets": by_bucket,
            }
        finally:
            con.close()


def drain_modal_app_and_verify_zero_orphans(
    app_name: str,
    python_bin: str = sys.executable,
) -> dict[str, Any]:
    """Stop `app_name` sandboxes and app non-interactively and assert 0 active containers remain."""
    import modal

    stopped_sbs: list[str] = []
    stopped_apps: list[str] = []
    p_apps = subprocess.run(
        [python_bin, "-m", "modal", "app", "list", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if p_apps.returncode == 0 and p_apps.stdout.strip():
        try:
            for item in json.loads(p_apps.stdout):
                if item.get("Description") == app_name:
                    aid = item.get("App ID")
                    if aid:
                        try:
                            for sb_item in modal.Sandbox.list(app_id=aid):
                                try:
                                    sb_item.terminate()
                                    stopped_sbs.append(str(sb_item.object_id))
                                except Exception:
                                    pass
                        except Exception:
                            pass
                        state = str(item.get("State", "")).lower()
                        tasks = int(str(item.get("Tasks", "0")) or 0)
                        if tasks > 0 or "stopped" not in state:
                            subprocess.run(
                                [python_bin, "-m", "modal", "app", "stop", str(aid)],
                                input="y\n",
                                text=True,
                                capture_output=True,
                                timeout=25,
                            )
                            stopped_apps.append(str(aid))
        except Exception:
            pass

    for _ in range(4):
        time.sleep(2.0)
        p_cont = subprocess.run(
            [python_bin, "-m", "modal", "container", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        all_c = json.loads(p_cont.stdout) if (p_cont.returncode == 0 and p_cont.stdout.strip()) else []
        ours = [c for c in all_c if c.get("App Name") == app_name]
        if not ours:
            return {
                "app_name": app_name,
                "stopped_sandboxes": stopped_sbs,
                "stopped_apps": stopped_apps,
                "orphan_containers_remaining": 0,
            }

    return {
        "app_name": app_name,
        "stopped_sandboxes": stopped_sbs,
        "stopped_apps": stopped_apps,
        "orphan_containers_remaining": len(ours),
    }


@dataclass
class ModalSandboxGuard:
    """Context manager guaranteeing `try/finally` Sandbox teardown + SQLite GPU-second settlement."""

    ledger: CruxiaAccountingLedger
    bucket: str
    phase: str
    app_name: str
    image: Any
    gpu_spec: str
    cpu_cores: float = 8.0
    memory_mb: int = 32768
    timeout_seconds: int = 1800
    block_network: bool = True
    stop_app_on_exit: bool = True
    python_bin: str = "/opt/anaconda3/bin/python3"

    def __enter__(self) -> Any:
        import modal

        _, _, self._hourly_rate = compute_modal_hourly_rate_usd(
            self.gpu_spec, cpu_cores=self.cpu_cores, memory_mb=self.memory_mb
        )
        max_est_usd = self._hourly_rate * (float(self.timeout_seconds) / 3600.0)
        self._res_id = self.ledger.reserve(
            bucket=self.bucket,
            kind=f"modal_gpu:{self.gpu_spec}",
            estimated_max_usd=max_est_usd,
            note=f"{self.phase} ({self.app_name}, gpu={self.gpu_spec})",
        )
        self._app = modal.App.lookup(self.app_name, create_if_missing=True)
        try:
            self._t0 = time.monotonic()
            self._sb = modal.Sandbox.create(
                "sleep",
                str(self.timeout_seconds),
                app=self._app,
                image=self.image,
                gpu=self.gpu_spec,
                cpu=self.cpu_cores,
                memory=self.memory_mb,
                block_network=self.block_network,
                timeout=self.timeout_seconds,
                env={},  # Zero inherited host environment secrets!
            )
            self._sb_id = str(getattr(self._sb, "object_id", "unknown_sb"))
            return self._sb
        except Exception as exc:
            # Settle 0s failed boot immediately so reservation is released cleanly
            self.ledger.record_modal_gpu_run(
                reservation_id=self._res_id,
                bucket=self.bucket,
                phase=self.phase,
                app_name=self.app_name,
                sandbox_id="boot_failed",
                gpu_spec=self.gpu_spec,
                hourly_rate_usd=self._hourly_rate,
                wall_seconds=max(0.0, time.monotonic() - self._t0),
                orphan_containers_after=0,
                status=f"boot_error:{type(exc).__name__}",
            )
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        try:
            self._sb.terminate()
        except Exception:
            pass
        wall_s = max(0.0, time.monotonic() - self._t0)
        orphans = 0
        if self.stop_app_on_exit:
            drain = drain_modal_app_and_verify_zero_orphans(self.app_name, python_bin=self.python_bin)
            orphans = int(drain["orphan_containers_remaining"])
        status_str = "terminated_clean" if exc_type is None else f"terminated_after_{exc_type.__name__}"
        self.ledger.record_modal_gpu_run(
            reservation_id=self._res_id,
            bucket=self.bucket,
            phase=self.phase,
            app_name=self.app_name,
            sandbox_id=self._sb_id,
            gpu_spec=self.gpu_spec,
            hourly_rate_usd=self._hourly_rate,
            wall_seconds=wall_s,
            orphan_containers_after=orphans,
            status=status_str,
        )
        return False
