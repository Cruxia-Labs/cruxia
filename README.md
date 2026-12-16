# Cruxia — Verified Multi-Silicon 12-Gate PyTorch Qualifier & Runtime Loader

Catch silent GPU numerical drift, non-contiguous stride overwrites, and autograd corruptions before they ruin a training or serving run, and stamp every verified kernel with an offline Ed25519 `.crux` receipt.

[![PyPI](https://img.shields.io/badge/PyPI-cruxia_0.1.2-EB0F10?style=flat-square)](https://pypi.org/project/cruxia/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-111111?style=flat-square)](LICENSE)
[![Telemetry: Zero](https://img.shields.io/badge/Telemetry-CRUXIA__NO__TELEMETRY%3D1-111111?style=flat-square)](#airgapped-default--permanent-ip-firewall)
[![Action: GitHub CI](https://img.shields.io/badge/CI-GitHub_Action-111111?style=flat-square)](action.yml)

`cruxia` extracts `TorchDynamo` and `torch.fx` forward+backward subgraphs from `torch.nn.Module` workloads, checks every candidate against an IEEE-754 `FP64` differential oracle across 12 universal stride, canary-buffer, autograd, and boundary gates, and signs fragment-level `.crux` v2 receipts stamping any unverified fallback `UNVERIFIED_EAGER`.

---

## 30-Second Quickstart (`CRUXIA_NO_TELEMETRY=1` Default)

```bash
# Open Apache-2.0 12-Gate Qualifier + optional closed-core binary runtime (free on 1 GPU):
pip install "cruxia[runtime]"

# 1. Pure declarative tensor operator AST qualification (zero imports / zero I/O)
cruxia qualify --declarative-op "F.silu(gate) * up" --out-receipt decl.crux.json

# 2. Differential qualification of a candidate kernel against a reference (alias: `cruxia gate`)
cruxia qualify path/to/candidate.py:build_workload \
  --reference path/to/reference.py:build_workload \
  --out-receipt qualify.crux.json

# 3. Fail-closed FP64 -> Certified Pure-FP32 cost-arbitrage router for NVIDIA L40S / Ada
cruxia arbitrage path/to/solver.py:build_workload \
  --silicon nvidia_sm89_ada \
  --gpu-hours 1000 \
  --out-receipt arb.crux.json

# 4. Offline Ed25519 + canonical SHA-256 receipt verification (0 network calls)
cruxia verify-receipt arb.crux.json
```

### PyTorch `torch.compile` Drop-In (`cruxia-runtime`)

```python
import torch, cruxia_runtime  # registers "cruxia", "cruxia_downcast", and "cruxia_auto"

fast_model = torch.compile(model, backend="cruxia")
auto_solver = torch.compile(fp64_solver, backend="cruxia_auto")  # CERTIFIED_PURE_FP32 or FAIL_CLOSED_NATIVE_FP64
```

### Add to GitHub Actions (5 Lines)

```yaml
- uses: Cruxia-Labs/cruxia@v1
  with:
    target: path/to/candidate.py:build_workload
    reference: path/to/reference.py:build_workload
```

---

## Supported Silicon Contracts & Verified Benchmarks

| Contract / Benchmark | Verified Standing (Exact Denominators) |
| :--- | :--- |
| **`--silicon` Contracts** | `nvidia_sm100_blackwell` (`B200`), `nvidia_sm90_hopper` (`H100`/`H200`), `nvidia_sm89_ada` (`L40S`), `nvidia_sm80_ampere` (`A100`), `amd_gfx942_mi300x` (`MI300X`, `fp8_e4m3fnuz`), `aws_trn1_trn2_neuron` (`Trainium`, Host-CPU `FP64` Bridge). Receipts always stamp `executed_device` honestly separate from `target_silicon_contract`. |
| **5-Chip Verified Kernel Matrix** | **`408 / 408` (`100%`)** `12 / 12`-verified units: `360 / 360` across `NVIDIA B200`/`H100`/`A100`/`L40S` (`1.65x` Cold-L2 geomean vs. `torch.compile`, `3.43x` vs. native PyTorch, `28 / 29` zero-shot `H100 -> B200` portability) + `48 / 48` on `AMD MI300X` (`2.43x` Cold-L2 geomean, `48W / 0L`). |
| **Blind OSS Forensics Audit** | **`59` live repository defects** uncovered across `15 / 16` audited AI stacks (+ `1` PyTorch/cuDNN observation, **`0 / 28` distinct control false alarms**; `apple/ml-cross-entropy` verified `100%` clean) + **`9` 3D-engine `HEAD` bugs** across `gsplat`, `Blender Cycles`, and `Mitsuba 3` (`0 / 24` false alarms). |
| **Offline `< 12 ms` Browser Verifier** | Drop any signed `.crux.json` receipt into [cruxia.ai/verify/](https://cruxia.ai/verify/) or [cruxfile.org/](https://cruxfile.org/) with Wi-Fi disabled. |

---

## Scope Fence: Open Qualifier (`Apache-2.0`) vs. Closed-Core Binary Runtime

- **Included in `cruxia` (`Apache-2.0`):** Full 12-Gate `FP64` differential oracle via `cruxia qualify`, declarative AST validation, honest hardware-provenance stamping, offline Ed25519 `.crux` v2 receipt verification, local zero-egress FX compilation, and runtime loader hooks.
- **Distributed separately in `cruxia-runtime` (`CRUXIA-BINARY-RUNTIME-1.0`):** `torch.compile(..., backend="cruxia_auto")` fail-closed cost-arbitrage routing, `FP64` to pure `FP32` re-anchoring via `cruxia arbitrage` and `cruxia downcast`, and Gate-13 Zero-LUT shader compilation. Single-GPU developer machines run free with `WORLD_SIZE <= 1`; multi-GPU clusters verify offline Ed25519 `CRUXIA_LICENSE_KEY` tokens via `mars@cruxia.ai`.

## Airgapped Default & Permanent IP Firewall

- **Zero Egress by Default (`CRUXIA_NO_TELEMETRY=1`):** Verified under OS-level `sandbox-exec` network denial (`0` outbound sockets across `qualify`, `compile`, `arbitrage`, `downcast`, and `license-status`).
- **Zero Customer or Trial Code Ever Trains Our Weights:** Trajectory archival is hard-blocked in code for `customer_vpc` and external trials even if opt-in is passed.

---

**Cruxia-Labs Ecosystem:** [`onesesh`](https://github.com/Cruxia-Labs/onesesh) · [`collexiv-capsules`](https://github.com/Cruxia-Labs/collexiv-capsules) · [`er1-spec`](https://github.com/Cruxia-Labs/er1-spec) · [`campanile`](https://github.com/Cruxia-Labs/campanile)

Licensed under **Apache-2.0** · Contact: `mars@cruxia.ai`
