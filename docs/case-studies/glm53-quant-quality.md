# Case study: GLM-5.3 quant quality

**Status:** completed paired evaluation of served stacks on eight Sparks. This is not a general low-bit verdict: exlr8 ran on gr8 with MTP/DFlash2 enabled, while FP8 and RadixArk NVFP4 ran on vLLM with MTP off.

## Design

The campaign compared official FP8, RadixArk NVFP4 and KindlingAI's ~3.9-bit bit387 EXLR8 arms using NLL/KL, top-1 agreement, same-weight execution floors, greedy first divergence, paired task benchmarks, truncation counts and exact McNemar tests. The four-Spark gr8 recipe is by bertholomus.

## Main results

- Both bit387 arms met the **fidelity half** of the first rule: median and mean KL were no higher than NVFP4's.
- On the thinking-off benchmark half, no bit387 arm was significantly below NVFP4. BFCL exact McNemar comparisons gave p=0.75 and p=1.00.
- The **thinking-on rule failed**: bit387 fp8-KV was significantly below NVFP4 on GPQA (p=0.031), and both bit387 arms had higher GPQA truncation rates. Thinking-off fp8-KV GPQA was also below FP8 (p=0.004).
- Bit387 prompt-path scores were bit-identical at C1 and C8 (96 rows, KL exactly zero). The non-zero restart floor belongs to FP8: median KL 0.0041, mean 0.0722, top-1 91.6%; a later single-user floor was median 0.0026, mean 0.0656, top-1 92.1%.
- The post-hoc follow-up covered 30 GPQA questions × 4 samples at a 64K cap, using **bit387 int4 KV only**: NVFP4 99/120 versus bit387 100/120, sign test over 30 questions p=0.625. It **met its own rule** but provides **no evidence of a gap either way**. The original fp8-KV thinking-on failure was not re-tested and remains unchanged. The follow-up was added after seeing the thinking-on results; its rule preceded its data, and NVFP4 used fresh seeds.

## Reusable lesson

Do not grade a quant from one accuracy table, one mean KL or a favorable follow-up. Pair the tasks, measure the execution floor, count truncations, report failed clauses, and keep transport failures out of the quality metric. The campaign also lost replies in transit and hit 429 retries; those are harness events, not model-quality evidence.

Full results and figures: [GLM-5.3 EXLR8 quality on eight Sparks](https://al-engr.com/glm53-exlr8-quality-8x-spark.html).
