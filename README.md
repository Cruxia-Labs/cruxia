# Cruxia

[![PyPI](https://img.shields.io/badge/PyPI-cruxia_0.2.1-EB0F10?style=flat-square)](https://pypi.org/project/cruxia/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-111111?style=flat-square)](LICENSE)
[![Telemetry: Off](https://img.shields.io/badge/Telemetry-Off_by_Default-111111?style=flat-square)](#privacy-and-network-behavior)
[![Action: GitHub CI](https://img.shields.io/badge/CI-GitHub_Action-111111?style=flat-square)](action.yml)

`cruxia` tests PyTorch GPU kernels against a double-precision (`FP64`) reference across 12 failure modes that standard `torch.allclose` unit tests miss: non-contiguous 1D–5D strided views, adjacent buffer overwrites, backward autograd detachment, and boundary `NaN`/`Inf` inputs.

Forward and backward subgraphs are extracted from `torch.nn.Module` workloads via `TorchDynamo` / `torch.fx` and written to an offline-verifiable Ed25519 receipt (`.crux.json`). Any eager fallback is marked `UNVERIFIED_EAGER` in the receipt rather than silently passing.

## Quickstart

```bash
# Install the Apache-2.0 12-check qualifier + optional prebuilt runtime (free on 1 GPU):
pip install "cruxia[runtime]==0.2.1"

# 1. Check a single tensor expression (no imports or file I/O needed)
cruxia qualify --declarative-op "F.silu(gate) * up" --out-receipt decl.crux.json

# 2. Diff a candidate kernel against a reference implementation
cruxia qualify path/to/candidate.py:build_workload \
  --reference path/to/reference.py:build_workload \
  --out-receipt qualify.crux.json

# 3. Lower an FP64 solver to verified pure-FP32 for NVIDIA L40S / Ada (via cruxia-runtime)
cruxia downcast path/to/solver.py:build_workload \
  --silicon nvidia_sm89_ada \
  --out-receipt l40s.crux.json

# 4. Run the pure-FP32 production workload benchmark (77 GHz Radar+EKF, 10,000 km 3DGS, Stiff PDE)
cruxia arbitrage-bench --out-receipt arbitrage.crux.json

# 5. Benchmark bit-exact order-invariant sub-byte AllReduce (12.36x WAN / 5.12x zero-zlib across 5 trees)
cruxia subbyte-bench --out-receipt subbyte.crux.json
python3 examples/repro_8rank_subbyte_allreduce_invariance.py

# 6. Inspect offline adoption tiers or store a multi-GPU Ed25519 token (0 network calls)
cruxia tiers
cruxia activate crxlic2_<TOKEN>
cruxia verify-receipt decl.crux.json
```

### PyTorch `torch.compile` backend (`cruxia-runtime`)

```python
import torch, cruxia_runtime  # registers backend="cruxia" and backend="cruxia_downcast"

fast_model = torch.compile(model, backend="cruxia")
l40s_solver = torch.compile(fp64_solver, backend="cruxia_downcast")
```

### GitHub Actions

```yaml
- uses: Cruxia-Labs/cruxia@v1
  with:
    target: path/to/candidate.py:build_workload
    reference: path/to/reference.py:build_workload
```

## Four ways to run (by integration effort)

All fixed-term multi-GPU passes validate 100% offline with zero network sockets, credit 100% toward Annual Fleet licenses within 90 days, and include a 30-day `< 1e-4` numerical-parity refund guarantee.

| Ease Level | Effort | Scope & Fixed-Term COTS Price | Self-Serve Path |
| :--- | :--- | :--- | :--- |
| **01 · 45s Free Local** | `0` login, `0` key | `1 GPU` forever (`$0`) · `.edu` `16-GPU` 90d key (`$0`) | [cruxia.ai/pricing/?ease=0](https://cruxia.ai/pricing/?ease=0) |
| **02 · 60s Offline Key** | `1` token, `0` sockets | `8 GPUs` (`$49` / 14d or `$195` / 90d) · `32 GPUs` (`$950` / 90d) | [cruxia.ai/pricing/?ease=1](https://cruxia.ai/pricing/?ease=1) |
| **03 · 0-Code 24h Proof** | `0` repo changes | `$250` synthetic kernel receipt · `5%` Month-1 savings · `$295` 3D/Metal pack | [cruxia.ai/pricing/?ease=2](https://cruxia.ai/pricing/?ease=2) |
| **04 · Fleet & Airgap VPC** | K8s Secret + SBOM | `$495` Cloud `128-GPU` cert · `$4,900` / `$9,500` `64-GPU` · `$24,500+` `256+ GPU` | [cruxia.ai/pricing/?ease=3](https://cruxia.ai/pricing/?ease=3) |

Machine-readable CycloneDX 1.5 SBOM: [`cruxia-runtime-0.2.1.sbom.cdx.json`](https://cruxia.ai/downloads/cruxia-runtime-0.2.1.sbom.cdx.json) · COTS Terms: [`CRUXIA_SELF_SERVE_COTS_TERMS.md`](https://cruxia.ai/downloads/CRUXIA_SELF_SERVE_COTS_TERMS.md).

## Measured 12-check verification coverage

| Scope | Measured Result |
| :--- | :--- |
| **Supported `--silicon` targets** | `nvidia_sm100_blackwell` (`B200`), `nvidia_sm90_hopper` (`H100`/`H200`), `nvidia_sm89_ada` (`L40S`), `nvidia_sm80_ampere` (`A100`), `amd_gfx942_mi300x` (`MI300X`, `fp8_e4m3fnuz`), and `aws_trn1_trn2_neuron` (`Trainium` host-CPU `FP64` bridge). Receipts record `executed_device` separately from `target_silicon_contract`. |
| **Open-source GPU audit** | Pointed at 16 open-source AI repositories on an `H100`, the 12-check gate uncovered 59 repository defects across 15 of 16 projects plus 1 PyTorch/cuDNN 4D backward-stride bug, with 0 false alarms across 28 clean control probes. `apple/ml-cross-entropy` passed all 12 checks with 0 defects. |
| **3D / rendering kernels** | Uncovered 9 `HEAD` defects across `gsplat`, `Blender Cycles`, and `Mitsuba 3` with 0 false alarms across 24 control checks. |
| **5-chip compiled matrix** | 408 of 408 benchmarked ops passed all 12 checks: 360 of 360 across NVIDIA `B200`, `H100`, `A100`, and `L40S` (`1.65x` Cold-L2 geomean vs. `torch.compile`) and 48 of 48 on AMD `MI300X` (`2.43x` Cold-L2 geomean). |

Receipts verify offline via `cruxia verify-receipt` or in a browser with Wi-Fi disabled at [cruxia.ai/verify/](https://cruxia.ai/verify/).

## Package boundary (`cruxia` vs. `cruxia-runtime`)

- **In this repository — `cruxia` (`Apache-2.0`):** `cruxia qualify` for 12-check `FP64` differential testing, the declarative AST checker, `cruxia verify-receipt` for offline Ed25519 receipt verification, `cruxia tiers`, `cruxia activate`, `cruxia compile` for local `torch.fx` wrapping, and runtime loader hooks.
- **Separate prebuilt runtime — `cruxia-runtime` (`CRUXIA-BINARY-RUNTIME-1.0`):** `torch.compile`, `cruxia downcast` for `FP64` to pure-`FP32` lowering, `cruxia compile-shader`, and `cruxia subbyte-bench` for bit-exact sub-byte `AllReduce` run free on single-GPU machines (`WORLD_SIZE <= 1`). Multi-GPU cluster runs verify an offline Ed25519 `CRUXIA_LICENSE_KEY` (`https://cruxia.ai/pricing/`).

## Privacy and network behavior

Outbound telemetry is off by default (`CRUXIA_NO_TELEMETRY=1`, verified under macOS `sandbox-exec` socket denial); code stays on local hardware.

---

Related tools in [Cruxia-Labs](https://github.com/Cruxia-Labs): [`onesesh`](https://github.com/Cruxia-Labs/onesesh) · [`collexiv-capsules`](https://github.com/Cruxia-Labs/collexiv-capsules) · [`er1-spec`](https://github.com/Cruxia-Labs/er1-spec) · [`sagrada-linter`](https://github.com/Cruxia-Labs/sagrada-linter) · [`sagrada-distill`](https://github.com/Cruxia-Labs/sagrada-distill) · [`sagrada-mcp`](https://github.com/Cruxia-Labs/sagrada-mcp) · [`campanile`](https://github.com/Cruxia-Labs/campanile) · [`buto`](https://github.com/Cruxia-Labs/buto)

Apache-2.0 · `mars@cruxia.ai`
