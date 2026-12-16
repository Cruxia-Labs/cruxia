# Cruxia

[![PyPI](https://img.shields.io/badge/PyPI-cruxia_0.1.1-EB0F10?style=flat-square)](https://pypi.org/project/cruxia/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-111111?style=flat-square)](LICENSE)
[![Telemetry: Off](https://img.shields.io/badge/Telemetry-Off_by_Default-111111?style=flat-square)](#privacy-and-network-behavior)
[![Action: GitHub CI](https://img.shields.io/badge/CI-GitHub_Action-111111?style=flat-square)](action.yml)

`cruxia` tests PyTorch GPU kernels against a double-precision (`FP64`) reference across 12 failure modes that standard `torch.allclose` unit tests miss: non-contiguous 1D–5D strided views, adjacent buffer overwrites, backward autograd detachment, and boundary `NaN`/`Inf` inputs.

It extracts forward and backward subgraphs from `torch.nn.Module` workloads via `TorchDynamo` / `torch.fx` and writes an offline-verifiable Ed25519 receipt (`.crux.json`). Any eager fallback is marked `UNVERIFIED_EAGER` in the receipt rather than silently passing.

## Quickstart

```bash
pip install cruxia

# 1. Check a single tensor expression (no imports or file I/O needed)
cruxia qualify --declarative-op "F.silu(gate) * up" --out-receipt decl.crux.json

# 2. Diff a candidate kernel against a reference implementation
cruxia qualify path/to/candidate.py:build_workload \
  --reference path/to/reference.py:build_workload \
  --out-receipt qualify.crux.json

# 3. Wrap a local module behind the 12-check gate and emit a signed receipt
cruxia compile path/to/module.py:build_workload \
  --out-dir ./.cruxia_cache \
  --out-receipt compile.crux.json

# 4. Verify a receipt offline
cruxia verify-receipt compile.crux.json
```

### GitHub Actions

```yaml
- uses: Cruxia-Labs/cruxia@v1
  with:
    target: path/to/candidate.py:build_workload
    reference: path/to/reference.py:build_workload
```

## What the 12 checks cover and what we found

| Scope | Measured Result |
| :--- | :--- |
| **Supported `--silicon` targets** | `nvidia_sm100_blackwell` (`B200`), `nvidia_sm90_hopper` (`H100`/`H200`), `nvidia_sm89_ada` (`L40S`), `nvidia_sm80_ampere` (`A100`), `amd_gfx942_mi300x` (`MI300X`), and `aws_trn1_trn2_neuron` (`Trainium` host-CPU `FP64` bridge). Receipts record `executed_device` separately from `target_silicon_contract`. |
| **Open-source GPU audit** | Pointed at 16 open-source AI repositories on an `H100`, the 12-check gate uncovered 59 repository defects across 15 of 16 projects (plus 1 PyTorch/cuDNN 4D backward-stride bug) with 0 false alarms across 28 clean control probes. `apple/ml-cross-entropy` passed all 12 checks with 0 defects. |
| **3D / rendering kernels** | Uncovered 9 `HEAD` defects across `gsplat`, `Blender Cycles`, and `Mitsuba 3` (0 false alarms across 24 control checks). |
| **5-chip compiled matrix** | 408 of 408 benchmarked ops passed all 12 checks: 360 of 360 across NVIDIA `B200`, `H100`, `A100`, and `L40S` (`1.65×` Cold-L2 geomean vs. `torch.compile`) and 48 of 48 on AMD `MI300X` (`2.43×` Cold-L2 geomean). |

Receipts verify offline via `cruxia verify-receipt` or in a browser with Wi-Fi disabled at [cruxia.ai/verify/](https://cruxia.ai/verify/) and [cruxfile.org](https://cruxfile.org/).

## What is in this package vs. `cruxia-runtime`

- **In this repository (`Apache-2.0`):** `cruxia qualify` for 12-check `FP64` differential testing, the declarative AST checker, `cruxia verify-receipt` for offline Ed25519 receipt verification, and `cruxia compile` for local `torch.fx` wrapping.
- **Separate prebuilt runtime (`cruxia-runtime`):** Multi-GPU kernel synthesis via `--cloud-synthesize` and the `downcast` / `compile-shader` passes are not included in this source package. Those subcommands exit with a clear message here and ship separately for commercial evaluation or VPC deployment (`mars@cruxia.ai`).

## Privacy and network behavior

`cruxia` makes zero outbound network calls by default (`CRUXIA_NO_TELEMETRY=1`, verified under macOS `sandbox-exec` socket denial). Local workloads stay on your machine.

---

Related tools in [Cruxia-Labs](https://github.com/Cruxia-Labs): [`onesesh`](https://github.com/Cruxia-Labs/onesesh) · [`er1-spec`](https://github.com/Cruxia-Labs/er1-spec) · [`sagrada-linter`](https://github.com/Cruxia-Labs/sagrada-linter) · [`sagrada-distill`](https://github.com/Cruxia-Labs/sagrada-distill) · [`sagrada-mcp`](https://github.com/Cruxia-Labs/sagrada-mcp) · [`campanile`](https://github.com/Cruxia-Labs/campanile) · [`buto`](https://github.com/Cruxia-Labs/buto)

Apache-2.0 · `mars@cruxia.ai`
