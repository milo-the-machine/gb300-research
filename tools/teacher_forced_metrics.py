#!/usr/bin/env python3
"""Chunked teacher-forced parity metrics for large logits arrays."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np


def load_array(path, rows=None, vocab=None, dtype="float32"):
    path = Path(path)
    if path.suffix == ".npy":
        if rows is not None or vocab is not None:
            warnings.warn("--rows/--vocab are ignored for .npy input", stacklevel=2)
        return np.load(path, mmap_mode="r")
    if rows is None or vocab is None:
        raise ValueError("raw arrays require --rows and --vocab")
    dt = np.dtype(dtype)
    expected = rows * vocab * dt.itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"raw file has {actual} bytes, expected {expected}")
    return np.memmap(path, dtype=dt, mode="r", shape=(rows, vocab))


def load_targets(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(np.int64, copy=False)
    return np.loadtxt(path, dtype=np.int64, ndmin=1)


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    z = np.exp(x - m)
    return (x - m) - np.log(np.sum(z, axis=-1, keepdims=True))


def evaluate(reference, pilot, targets, chunk=64):
    if reference.shape != pilot.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {pilot.shape}")
    rows, vocab = reference.shape
    if len(targets) < rows:
        raise ValueError(f"targets has {len(targets)} rows, need at least {rows}")
    targets = targets[:rows]
    top1 = 0
    margins = []
    deltas = []
    kls = []
    nll_ref = 0.0
    nll_pilot = 0.0
    max_delta_position = None
    max_margin_position = None
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        r = np.asarray(reference[start:end], dtype=np.float64)
        p = np.asarray(pilot[start:end], dtype=np.float64)
        if not np.all(np.isfinite(r)) or not np.all(np.isfinite(p)):
            raise ValueError(f"non-finite logits in rows {start}:{end}")
        lr = log_softmax(r)
        lp = log_softmax(p)
        t = np.asarray(targets[start:end], dtype=np.int64)
        if np.any((t < 0) | (t >= vocab)):
            raise ValueError(f"target outside vocabulary in rows {start}:{end}")
        rtop = np.argpartition(r, -2, axis=1)[:, -2:]
        rtop = np.take_along_axis(r, rtop, axis=1)
        margin = np.abs(rtop[:, 0] - rtop[:, 1])
        disagree = np.argmax(r, axis=1) != np.argmax(p, axis=1)
        if np.any(disagree):
            local_margin = int(np.argmax(np.where(disagree, margin, -np.inf)))
            if not margins or margin[local_margin] > max(margins):
                max_margin_position = start + local_margin
        top1 += int(np.count_nonzero(~disagree))
        margins.extend(margin[disagree].tolist())
        target_ref = np.take_along_axis(lr, t[:, None], axis=1)[:, 0]
        target_pilot = np.take_along_axis(lp, t[:, None], axis=1)[:, 0]
        local_delta = int(np.argmax(np.abs(target_pilot - target_ref)))
        if not deltas or abs(target_pilot[local_delta] - target_ref[local_delta]) > max(np.abs(deltas)):
            max_delta_position = start + local_delta
        deltas.extend((target_pilot - target_ref).tolist())
        kls.extend(np.sum(np.exp(lr) * (lr - lp), axis=1).tolist())
        nll_ref += float(np.sum(-target_ref))
        nll_pilot += float(np.sum(-target_pilot))
    d = np.abs(np.asarray(deltas, dtype=np.float64))
    k = np.asarray(kls, dtype=np.float64)
    return {
        "rows": rows,
        "vocab": vocab,
        "top1": top1 / rows,
        "disagreements": rows - top1,
        "margin_max_at_disagreement": max(margins, default=0.0),
        "margin_max_position": max_margin_position,
        "delta_logprob_mean_abs": float(np.mean(d)),
        "delta_logprob_mean_signed": float(np.mean(deltas)),
        "delta_logprob_max_abs": float(np.max(d)),
        "delta_logprob_max_position": max_delta_position,
        "kl_mean": float(np.mean(k)),
        "kl_max": float(np.max(k)),
        "kl_p999": float(np.quantile(k, 0.999)),
        "relative_perplexity_delta": float(np.exp((nll_pilot - nll_ref) / rows) - 1.0),
        "relative_perplexity_delta_abs": float(abs(np.exp((nll_pilot - nll_ref) / rows) - 1.0)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--rows", type=int)
    ap.add_argument("--vocab", type=int)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--output")
    args = ap.parse_args()
    if args.chunk < 1:
        ap.error("--chunk must be positive")
    reference = load_array(args.reference, args.rows, args.vocab, args.dtype)
    pilot = load_array(args.pilot, args.rows, args.vocab, args.dtype)
    result = evaluate(reference, pilot, load_targets(args.targets), args.chunk)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
