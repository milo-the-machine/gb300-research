# Research index

This repo is a methods index, not a replacement for the full receipts. The linked public articles and recipe repository carry the larger figures, logs and serving configurations.

## This week's highest-value findings

| Area | Useful result | Evidence |
|---|---|---|
| DeepSeek-V4.1 eager-step cost | The fixed prefill penalty is per-dispatch Python/host latency. F1a (−5.0 ms), PF1 (−18.33 ms) and rung 384 + utilization pin shipped as Pg67c. Larger three-rung variants were rejected; requests above 256 uncached tokens still run eagerly. | [Case study](case-studies/dsv41-first-token-staircase.md) · [Fixed cost](https://al-engr.com/gb300-eager-step-fixed-cost.html) · [Three fixes](https://al-engr.com/gb300-three-fixes-one-day.html) |
| GLM-5.3 quant quality | Bit387 met the fidelity half and had no thinking-off deficit against NVFP4, but the thinking-on rule failed on GPQA/truncation. The post-hoc int4-KV follow-up met its own rule at 99/120 vs 100/120, p=0.625: no evidence of a gap either way; the fp8-KV failure was not re-tested. | [Case study](case-studies/glm53-quant-quality.md) · [Full article](https://al-engr.com/glm53-exlr8-quality-8x-spark.html) |
| Kimi-K3 kernels and slicing | The direct sliced path initially ran SiLU instead of the model's SiTU. Correcting it produced bit-repeatable slices and near-unity partition cosine. Whole-expert nondeterminism remained structural. | [Case study](case-studies/kimi-k3-situ-slicing.md) · [Results](https://al-engr.com/kimi-k3-optimization-first-results.html) |
| Kimi K3.1 numerical parity | A 65K eight-layer pilot fails TF-2. One largest-margin flip localizes to a last-slot near-tie; the forced control collapses amplification but narrowly fails its hidden-state thresholds. | [Case study](case-studies/kimi-k31-near-tie.md) · [Current status](https://al-engr.com/kimi-k31-exact-pod-plan.html) |
| Expert transport | The serialized eight-Spark C test head completed 10M rounds / 80M atoms with zero bad atoms, p50 184.672 µs and p99 244.577 µs. This is not loaded in-engine evidence. | [Transport method](methods/expert-transport.md) · [Current status](https://al-engr.com/kimi-k31-exact-pod-plan.html) |
| Engine comparison | Ash Hart's TensorFold is a design oracle for slicing and fixed-order reduction, not a reusable K3.1 server or a K3.1 speed forecast. | [K3 research report](https://al-engr.com/kimi-k3-4bit-optimization-plan.html) · [Matched comparison](https://al-engr.com/kimi-k3-tensorfold-vs-vllm-same-pod.html) · [TensorFold](https://github.com/ashhart/TensorFold) |
| Flare comparison | The DSV4.1 C32 gap was corrected to 1.47× on like-for-like load. A separate cold large-prefix head-of-line block was also found. | [Full article](https://al-engr.com/gb300-three-fixes-one-day.html) |

## Reusable methods

- [Determinism and parity controls](methods/determinism.md)
- [MoE route-margin validation](methods/route-margin.md)
- [Benchmark design and batching floors](methods/benchmarking.md)
- [Expert slicing and SiTU checks](methods/expert-slicing.md)
- [Expert transport evidence](methods/expert-transport.md)

## Serving recipes

Production-style serving configurations, schemas and tests live in [J-M-Recipes/recipes](https://github.com/J-M-Recipes/recipes). Keep this repo focused on analysis and evidence; keep deployable recipes there.

## Not yet covered here

- Full-model K3.1 quality and generation.
- RTX PRO 6000 / GB300 cross-host parity.
- Loaded in-engine transport and cross-architecture execution.
- A complete memory-placement solver. Existing placement results are workload- and topology-specific, not a general optimizer.
