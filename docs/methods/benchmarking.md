# Benchmark design and batching floors

A model comparison is only as good as its control for execution noise.

## Use paired evidence

- Same prompts, token IDs, seeds, output limits and scoring path.
- Same-weight A/A runs to measure the batching, concurrency and chunking floor.
- First-divergence position for greedy decoding, not just final text similarity.
- Paired task statistics where appropriate, with truncation counts visible.
- A transport failure is a harness failure, not a model-quality failure.

## Report the floor beside the delta

Mean KL can be dominated by a few batch-sensitive positions. Report median, mean, top-1 and a same-weight floor. A treatment difference near that floor is not evidence of a quant or kernel quality change.

For task benchmarks, prefer paired exact tests such as McNemar when both models answer the same items. Do not replace them with overlapping confidence intervals or an unpaired headline comparison.

## Workload classes matter

Code generation, prose, math, agent tool calls and long-context retrieval can produce different speed and quality rankings. Report the class for every number. A burst of one synthetic prompt is not a concurrency result.

## Harness controls

- Verify token IDs and prompt hashes across arms.
- Count timeouts, truncations and missing answers separately.
- Detect half-open connections and retry-created orphan requests.
- Make result completion gates explicit; never silently drop short phases.
- Re-run the analysis script on the raw receipts before publishing its numbers.

The GLM-5.3 case study is a concrete example of these controls changing the interpretation of a quant comparison.
