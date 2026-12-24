#!/usr/bin/env python3
"""Reproduce 8-rank sub-byte AllReduce compression and 0-ULP tree invariance."""
from functools import reduce
import numpy as np
import cruxia_runtime as cr


def fold_tree(items, op):
    return items[0] if len(items) == 1 else op(fold_tree(items[: len(items) // 2], op), fold_tree(items[len(items) // 2 :], op))


rng = np.random.default_rng(20261224)
ranks = [rng.normal(0.0, 0.015, 65536).astype(np.float32) for _ in range(8)]
for r in range(8):  # Inject +-600 cross-rank outlier spikes that cancel in float64
    ranks[r][::2048] = np.float32(600.0 * (-1) ** r + 0.02 * r - 0.07)

add_f32 = lambda a, b: np.float32(a + b)
f32_left, f32_right, f32_tree = reduce(add_f32, ranks), reduce(add_f32, reversed(ranks)), fold_tree(ranks, add_f32)
fp32_drift = float(max(np.max(np.abs(f32_left - f32_right)), np.max(np.abs(f32_left - f32_tree))))

for mode in ("wan_entropy", "fast_bitpack"):
    pkts = [cr.encode_subbyte_allreduce_packet(x, mode=mode, precision_bits=2) for x in ranks]
    comb = cr.combine_subbyte_allreduce_packets
    btrfly = [pkts[i] for i in (0, 4, 2, 6, 1, 5, 3, 7)]
    trees = [reduce(comb, pkts), reduce(comb, reversed(pkts)), reduce(comb, pkts[3:] + pkts[:3]), fold_tree(pkts, comb), fold_tree(btrfly, comb)]
    assert len(set(trees)) == 1, f"Tree mismatch in {mode}"
    out = cr.decode_subbyte_allreduce_packet(trees[0])
    ratio = sum(x.nbytes for x in ranks) / sum(len(p) for p in pkts)
    print(f"{mode:12s} | wire={ratio:5.2f}x | 5-tree packet/tensor ULP drift=0 | fp32 tree drift={fp32_drift:.3e} | shape={out.shape}")
