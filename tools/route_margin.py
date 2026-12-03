#!/usr/bin/env python3
"""Inspect adjusted MoE router scores and the top-k cut.

Uses float64 and score-descending/index-ascending selection for analysis. This
is not a claim about an engine's fp32, torch.topk, or group-limited selection.
"""
import argparse
import json

import numpy as np


def adjusted_scores(raw, bias):
    raw = np.asarray(raw, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if raw.shape != bias.shape:
        raise ValueError(f"shape mismatch: {raw.shape} vs {bias.shape}")
    if raw.ndim != 1:
        raise ValueError(f"expected one-dimensional scores, got {raw.shape}")
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(bias)):
        raise ValueError("raw logits and bias must be finite")
    return 1.0 / (1.0 + np.exp(-raw)) + bias


def select_topk(scores, k):
    if k < 1 or k >= scores.size:
        raise ValueError("topk must be between 1 and expert count - 1")
    order = np.lexsort((np.arange(scores.size), -scores))
    return order[:k], order[k]


def analyze(raw, bias, pair, topk):
    scores = adjusted_scores(raw, bias)
    selected, excluded = select_topk(scores, topk)
    a, b = pair
    if a < 0 or b < 0 or a >= scores.size or b >= scores.size:
        raise ValueError("pair contains an invalid expert ID")
    order = np.lexsort((np.arange(scores.size), -scores))
    ranks = np.empty(scores.size, dtype=np.int64)
    ranks[order] = np.arange(1, scores.size + 1)
    pair_ranks = sorted((int(ranks[a]), int(ranks[b])))
    return {
        "experts": int(scores.size),
        "topk": int(topk),
        "selected": selected.tolist(),
        "first_excluded": int(excluded),
        "cut_margin": float(scores[selected[-1]] - scores[excluded]),
        "pair": [int(a), int(b)],
        "pair_ranks": {str(a): int(ranks[a]), str(b): int(ranks[b])},
        "pair_straddles_cut": pair_ranks == [topk, topk + 1],
        "adjusted_scores": {str(a): float(scores[a]), str(b): float(scores[b])},
        "adjusted_gap_a_minus_b": float(scores[a] - scores[b]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, help=".npy raw router logits")
    ap.add_argument("--bias", required=True, help=".npy correction bias")
    ap.add_argument("--pair", type=int, nargs=2, required=True)
    ap.add_argument("--topk", type=int, default=16)
    args = ap.parse_args()
    result = analyze(np.load(args.raw), np.load(args.bias), args.pair, args.topk)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
