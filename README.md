# Cruxia — Verified Multi-Silicon 12-Gate PyTorch Qualifier

**Catch silent GPU numerical drift, non-contiguous stride overwrites, and autograd corruptions before they ruin a training run — and stamp every verified kernel with an offline Ed25519 `.crux` v2 receipt.**

[![PyPI](https://img.shields.io/badge/PyPI-cruxia_0.1.1-EB0F10?style=flat-square)](https://pypi.org/project/cruxia/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-111111?style=flat-square)](LICENSE)
[![Telemetry: Zero](https://img.shields.io/badge/Telemetry-CRUXIA__NO__TELEMETRY%3D1-111111?style=flat-square)](#airgapped-default--permanent-ip-firewall)
[![Action: GitHub CI](https://img.shields.io/badge/CI-GitHub_Action-111111?style=flat-square)](action.yml)

`cruxia` extracts `TorchDynamo` / `torch.fx` forward+backward subgraphs from arbitrary `torch.nn.Module` workloads, checks every candidate against an automatic `TorchDispatchMode` IEEE-754 `FP64` differential oracle across **12 universal stride, canary-buffer, autograd, and boundary gates**, and signs fragment-level `.crux` (`CANON_VERSION = 2`) receipts stamping any unverified fallback `UNVERIFIED_EAGER`.

---

## 30-Second Quickstart (`CRUXIA_NO_TELEMETRY=1` Default)

```bash
pip install cruxia

# 1. Pure declarative tensor operator AST qualification (zero imports / zero I/O)
cruxia qualify --declarative-op "F.silu(gate) * up" --out-receipt decl.crux.json

# 2. Differential qualification of a candidate kernel against a reference (alias: `cruxia gate`)
cruxia qualify path/to/candidate.py:build_workload \
  --reference path/to/reference.py:build_workload \
  --out-receipt qualify.crux.json

# 3. Local 12-gate verified compilation + Ed25519-signed `.crux` v2 receipt
cruxia compile path/to/module.py:build_workload \
  --out-dir ./.cruxia_cache \
  --out-receipt compile.crux.json

# 4. Offline Ed25519 + canonical SHA-256 receipt verification (0 network calls)
cruxia verify-receipt compile.crux.json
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
| **5-Chip Verified Kernel Matrix** | **`408 / 408` (`100%`)** `12 / 12`-verified units: `360 / 360` across `NVIDIA B200`/`H100`/`A100`/`L40S` (`1.65×` Cold-L2 geomean vs. `torch.compile`, `3.43×` vs. native PyTorch) + `48 / 48` on `AMD MI300X` (`2.43×` Cold-L2 geomean, `48W / 0L`). |
| **Blind OSS Forensics Audit** | **`59` live repository defects** uncovered across `15 / 16` audited AI stacks (+ `1` PyTorch/cuDNN observation, **`0 / 28` distinct control false alarms**; `apple/ml-cross-entropy` verified `100%` clean) + **`9` 3D-engine `HEAD` bugs** across `gsplat`, `Blender Cycles`, and `Mitsuba 3` (`0 / 24` false alarms). |
| **Offline `< 12 ms` Browser Verifier** | Drop any signed `.crux.json` receipt into [cruxia.ai/verify/](https://cruxia.ai/verify/) or [cruxfile.org/](https://cruxfile.org/) with Wi-Fi disabled. |

---

## Scope Fence: Open Qualifier vs. Closed-Core Synthesis Runtime

- **Included Here (`Apache-2.0`):** Full 12-Gate `FP64` differential oracle (`cruxia qualify` / `gate`), declarative AST validator, honest hardware-provenance stamper, Ed25519 `.crux` v2 signer/verifier (`verify-receipt`), and local zero-egress FX wrapper (`cruxia compile`).
- **Distributed Separately (`cruxia-runtime` / Enterprise VPC):** Multi-GPU cluster synthesis (`--cloud-synthesize`) and patented precision-lowering / Zero-LUT shader passes (`downcast`, `compile-shader`) fail closed here and ship separately under `CRUXIA-BINARY-RUNTIME-1.0` / `CRUXIA-SOURCE-EVAL-1.0` (`mars@cruxia.ai`).

## Airgapped Default & Permanent IP Firewall

- **Zero Egress by Default (`CRUXIA_NO_TELEMETRY=1`):** Verified under OS-level `sandbox-exec` network denial (`0` outbound sockets across `qualify` and `compile`).
- **Zero Customer or Trial Code Ever Trains Our Weights:** Trajectory archival is hard-blocked in code for `customer_vpc` and external trials even if opt-in is passed.

---

**Cruxia-Labs Ecosystem:** [`onesesh`](https://github.com/Cruxia-Labs/onesesh) · [`collexiv-capsules`](https://github.com/Cruxia-Labs/collexiv-capsules) · [`er1-spec`](https://github.com/Cruxia-Labs/er1-spec) · [`sagrada-linter`](https://github.com/Cruxia-Labs/sagrada-linter) · [`sagrada-distill`](https://github.com/Cruxia-Labs/sagrada-distill) · [`sagrada-mcp`](https://github.com/Cruxia-Labs/sagrada-mcp) · [`campanile`](https://github.com/Cruxia-Labs/campanile) · [`buto`](https://github.com/Cruxia-Labs/buto)

Licensed under **Apache-2.0** · Contact: `mars@cruxia.ai`
