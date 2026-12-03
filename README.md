# GB300 Research

Reproducible inference measurements and small analysis tools from James Meadlock's GB300 / DGX Spark lab.

The focus is **exact computation and evidence quality**: numerical parity, MoE routing and long-context determinism. This is not a serving engine, and no result here is a production-readiness claim by itself.

## What is useful here

- **Teacher-forced parity metrics** — chunked top-1, margin, Δlogprob, KL and perplexity evaluation over large logits files.
- **MoE route-margin analysis** — show when a tiny hidden-state difference can legitimately reverse the last expert pick.
- **Determinism methods** — controls for tier residency, stateful chunking, instrumentation and context shifts.
- **Measured case studies** — including the Kimi K3.1-Pro eight-layer pilot. TF-2 fails as written; one localized flip coincides with a `3.21e-5` last-slot near-tie, while causation and the other outliers remain open.

## Quick start

Requires Python 3.10+ and NumPy. Run commands from the repository root.

```bash
python3 -m unittest discover -s tests -v

python3 tools/teacher_forced_metrics.py \
  --reference reference.f32 --pilot pilot.f32 --targets ids.txt \
  --rows 65536 --vocab 163840 --chunk 64 --output parity.json

python3 tools/route_margin.py \
  --raw router-logits.npy --bias correction-bias.npy \
  --pair 755 860 --topk 16
```

The tools use chunked reads and float64 accumulation. They do not download model weights.

## Evidence rules

Every case study distinguishes:

| Label | Meaning |
|---|---|
| **Measured** | Produced by an executed run with retained artifacts. |
| **Derived** | Arithmetic over measured values; the calculation is shown. |
| **Open** | Not established; no pass is implied. |

A failed gate stays failed even when its cause is understood. Thresholds are fixed before reading results. A scoped pass is not silently promoted to a whole-model or whole-fleet pass.

## Contents

- [`docs/RESEARCH-INDEX.md`](docs/RESEARCH-INDEX.md) — the full research map and public receipts.
- [`docs/methods/determinism.md`](docs/methods/determinism.md) — reference and control design.
- [`docs/methods/route-margin.md`](docs/methods/route-margin.md) — near-tie-aware MoE validation.
- [`docs/methods/benchmarking.md`](docs/methods/benchmarking.md) — paired tests and batching floors.
- [`docs/methods/expert-slicing.md`](docs/methods/expert-slicing.md) — slicing, scale layout and SiTU checks.
- [`docs/methods/expert-transport.md`](docs/methods/expert-transport.md) — scoped transport evidence.
- [`docs/case-studies/`](docs/case-studies/) — DSV4.1, GLM-5.3, Kimi-K3 and K3.1 measured findings.
- [`tools/teacher_forced_metrics.py`](tools/teacher_forced_metrics.py) — chunked parity evaluator.
- [`tools/route_margin.py`](tools/route_margin.py) — adjusted router-score and top-k analysis.

Deployable serving configurations and schemas live in [J-M-Recipes/recipes](https://github.com/J-M-Recipes/recipes).

Public narrative and current pod status: [Kimi-K3.1-Pro on one Station and eight Sparks](https://al-engr.com/kimi-k31-exact-pod-plan.html).

## Contributing

Small, reproducible additions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md). Do not submit credentials, private network identifiers, giant logits, model weights or unsupported production claims.

## License

MIT — see [LICENSE](LICENSE).
