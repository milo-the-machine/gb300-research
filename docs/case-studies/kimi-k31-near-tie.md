# Case study: Kimi K3.1-Pro last-slot near-tie

**Status:** shelved. The experimental 4K Spark pilot is documented, but the combined GB300 + RTX PRO 6000 + Spark recipe effort is shelved. The pilot was not the full hardware target; the 8K residual remains open.

## Scope and provenance

- **Measured:** official Kimi K3.1-Pro MXFP4 revision `6d0a0202956796543364d666ab19c6ad1a494ee1`.
- **Measured:** 8 of 93 layers, one frozen 65,536-token corpus, one integrated pilot run across eight Sparks. A truncated-model result does not predict full-model behavior in either direction.
- **Measured:** the pilot uses one engine-owned Colibri Segment layer per Spark. “Segment” is Colibri's adapter for executing a contiguous layer range with engine-owned state. The matching reference uses the same Colibri source tree with routed experts forced to CPU. The source-tree revision was not recorded and is an evidence gap.
- **Measured:** reference logits SHA-256 `a708b00c192cb696c02030d64b771a3e0d591145b547fb3bb3c07d6c2428b4db`. Other raw receipts are held privately; corpus provenance is not published.
- **Open:** full-65K pilot self-determinism. A separate 1K pilot repeat was byte-identical, but that is not a 65K repeat.

The frozen TF-2 fallback was approved on December 1, 2026. Top-1 agreement must be ≥99.9%; every disagreement must have reference top-2 margin <0.01 logit units; teacher-forced target-token |Δlogprob| mean must be ≤0.005 and maximum ≤0.05 nats; KL(reference ‖ pilot) mean must be ≤1e-4 and p99.9 ≤0.01 nats; absolute relative perplexity delta must be ≤0.001.

## Measured result

| Metric | Measured | Original TF-2 bound | Result |
|---|---:|---:|---|
| Top-1 agreement | 0.9986877441 | ≥0.999 | **Fail** |
| Disagreements | 86 | — | — |
| Maximum reference margin at disagreement | 0.2120466 | every disagreement <0.01 | **Fail** |
| Mean absolute Δlogprob | 0.0007054322 | ≤0.005 | Pass |
| Maximum absolute Δlogprob | 0.4203434 | ≤0.05 | **Fail** |
| Mean KL(reference ‖ pilot) | 1.5073175e-5 | ≤1e-4 | Pass |
| KL p99.9 | 0.004050474 | ≤0.01 | Pass |
| Relative perplexity delta | 3.6716461e-5 | absolute value ≤0.001 | Pass |

The failure is real even though KL and perplexity pass.

## Localization at position 18383

**Measured:** a bounded full-prefix diagnostic exactly reproduced the disagreement with the largest reference top-2 margin:

- Δlogprob `0.0919351578`, KL `0.0068949959`, reference top-2 margin `0.2120466232`.
- Layers are zero-indexed. Layer 0 is dense and has no routed-expert selection. Layers 1–6 selected exactly the same 16 expert IDs as the reference.
- Layer 7 matched the first 15 experts and changed only slot 16: **755 → 860**. Reference expert 755 was rank 16; expert 860 was rank 17, the first excluded expert.
- The layer-7 input tensor (the output of zero-indexed layer 6) differed by max_abs `0.0001470298`, rel_l2 `0.0001295406`, cosine `0.9999998808`.
- Layer-7 output difference after the swap: rel_l2 `0.06352656`.

**Derived:** adjusted reference scores from the captured post-attention router input and official gate tensors:

| Expert | Raw logit | Sigmoid | Correction bias |
|---|---:|---:|---:|
| 755 | -0.8854801 | 0.29204345 | -0.02825992 |
| 860 | -1.0026689 | 0.26841700 | -0.00466554 |

The adjusted gap, `sigmoid(755)+bias(755) − sigmoid(860)−bias(860)`, was approximately **`3.207e-5`** in favor of 755. This is a post-sigmoid score gap, not a hidden-space distance.

## Forced-route control result

**Measured:** the 18K forced-route control completed.

- Pilot adjusted scores were 755 `0.263735473` and 860 `0.263737768`, a `-2.295e-6` opposite-sign gap. This passes the frozen score control.
- Forcing the reference route reduced layer-7 output rel_l2 from `0.06352656` to `0.00033220`, about 191×. Final top-1 matches and |Δlogprob| is `0.00055695`.
- The formal hidden-state control still **fails as written**: max_abs `0.00055401` exceeds 0.0005 and rel_l2 `0.00033220` exceeds 0.00025. Thresholds were not relaxed.
- A separate 16-token instrumentation-on/off pair was byte-identical.

The route flip explains most of the amplification, but the residual is unexplained. A per-layer drift profile is the next control; the 65K rerun and generation remain held.

## Per-layer profile — second control STOP

**Measured:** the completed reference/pilot profile at position 18383 is not smooth:

| Layer | rel_l2 |
|---|---:|
| 0 | 2.20e-7 |
| 1 | 3.29e-7 |
| 2 | 6.81e-5 |
| 3 | 0.00033205 |
| 4 | 0.00048544 |
| 5 | 0.00102595 |
| 6 | 0.00012954 |
| 7 forced | 0.00033220 |

Discrete steps occur at layers 2, 3 and 5, and the forced output/input ratio is 2.56. The second control's stop criteria are met. Layer 2 is the first meaningful divergence; the upstream numerical divergence is real and not merely a benign near-tie. The 65K rerun and generation remain held.

## Layer-2 forced-input localization

**Measured:** with the exact reference layer-2 input forced at position 18383, the pilot's pre-attention norm is exactly identical (abs 0, rel 0). The post-attention norm differs by abs `0.00022682` / rel `3.626e-5`, and the final hidden state differs by abs `0.00025270` / rel `6.8055e-5`, matching the original layer-2 divergence. The layer-2 route is unchanged by forcing.

The origin is localized to the **layer-2 attention sublayer path, pre-MoE**. Kernel versus carried state versus residual/norm remains unresolved. Layer 1 is also KDA and remains at the fp32 floor, so a generic KDA-kernel bug is unlikely. A three-layer reference capture is adding the missing attention-output and MoE-output taps.

**Measured five-tap result:** the three-layer reference hidden is byte-identical to the eight-layer reference hidden. With exact forced input, attention output differs by abs `0.000244616` / rel `0.000109708`; nrm_mlp by abs `0.000226822` / rel `3.626e-5`; MoE output by abs `5.492e-5` / rel `5.752e-5`; final hidden by abs `0.000252695` / rel `6.8055e-5`. **Attention output is the first divergent operation.** MoE receives an already-different input. Kernel versus carried KDA state remains unresolved.

**Root cause:** the state transplant is byte-identical and CPU/GPU dense is ruled out. Disabling the reference's KDA `by_step` optimization makes it match the pilot: attention rel `4.58e-7`, nrm_mlp rel `2.00e-7`, MoE output rel `4.54e-7`. The normal by_step reference differs at attention rel `0.000109698`. **The KDA by_step optimization is the divergence.** A 65K per-token reference rerun is under review.

**4K multi-boundary rung:** the per-token reference passes the original TF-2 thresholds against the unchanged pilot: top-1 `0.99951171875`, two disagreements with maximum margin `0.0007781982`, mean |Δlogprob| `0.000286953`, maximum `0.001407623`, mean KL `8.63e-8`, p99.9 `4.54e-6`. The 65K per-token reference is running; the original by_step 65K failure remains on record.

**65K per-token result:** TF-2 still fails. Top-1 is `0.999130249` with 57 disagreements; maximum disagreement margin is `0.1797767`; mean |Δlogprob| is `0.000403924` and maximum `0.2319374`; mean KL `4.0876e-6`, p99.9 `0.00123409`, relative perplexity delta `5.078e-5`. This improves on the by_step comparison but fails disagreement margins and maximum |Δlogprob|. No waiver.

**Bisection:** 4K passes; 8K, 16K and 32K all fail with the same max |Δlogprob| `0.193214`. The first failure is between 4K and 8K, consistent with position 4509. The 4K reference self-repeat is byte-identical.

**4509 localization:** the traced pilot reproduces the spike exactly. Layers 0–3 are at the floor; layer 7 reaches rel_l2 `0.0432097`. Only slot 16 changes, **376 → 545**; reference 376 is rank 16 and 545 rank 17, with adjusted margin `9.68575e-7`. Forcing 376 collapses layer-7 rel_l2 to `0.000791588` and final Δlogprob to `0.000136375`. The spike survives chunk 128 unchanged. Layers 4–6 routes match exactly; layer-5 taps show the numerical jump in attention (`nrm_attn` `4.207e-6`, `nrm_mlp` `0.000672654`, hidden `0.000796989`). Restoring post-layer-5 hidden alone does not restore route 376, but restoring post-layer-6 hidden gives a bit-exact layer-7 input, restores route 376 and reduces final Δlogprob to `0.000271797`. With exact current-position input at layer 6, `nrm_attn` is bit-exact but `nrm_mlp` is `0.000683604`; because only that position was patched, intrinsic layer-6 kernel difference versus drifted earlier-position K/V remains unresolved. Localization stopped per review budget.

**All-history resolution:** injecting reference post-layer-5 hidden at every position through 4509 collapses layer-6 `nrm_mlp` rel_l2 to `5.556e-7`, restores route 376 and reduces final Δlogprob to `9.441e-5`. The error originates in layer-0–5 outputs over the history; layers 6 and later are not the source on this input. Whether the upstream error is benign numerical noise or a defect is unresolved. This is one position, not a population rate; 65K TF-2 still fails.

**Scoped 4K recipe evidence:** reference chunk-order control has zero flips and max |Δlogprob| `2.233e-5`. Eight short frozen prompts ×64 greedy tokens plus two 3,800-token prompts ×64 and one 100-token prompt ×1,024 are **11/11 token-identical** to the reference. Pilot self-repeat is 8/8 token- and per-step-logit-identical. Over-cap requests fail closed. **The exact-top-of-window case fails:** 3,800+296 diverges at generated token 212 (logit row 4011), with reference/pilot margins `0.000298977` / `0.000382423`. Reference repeat is exact. Teacher-forced replay shows a flat mean absolute logit difference around `0.00029` across the full window, with no step or ramp. This is systematic numeric difference plus a near-tie, not position dependence; no lower cap is justified and the 4K recipe is not clean.

**TF32 root cause:** the PyTorch container had CUDA TF32 enabled and matmul precision `high`. At position 0, all layer hidden states match around `1e-7`, while the GPU lm_head causes the logit offset. TF32 off + `highest` reduces head error to `5.188e-7` mean and passes the full 296-token topwindow case. CPU-head control also passes. TF32-on reproduces the original token-212 divergence. The 4K prefix now has zero flips and max |Δlogprob| `2.670e-5`. **8K still fails** with max |Δlogprob| `0.192974` at the sparse 4509 spike; that residual is a separate long-context bug.

**Experimental 4K recipe:** the drop-1024 control has zero flips; original 4509 content at 3485 has Δlogprob `2.861e-6`. Cancel recovery is exact after a SIGPIPE fix, and clean-directory reproduction matches tokens and per-step logits. See [the scoped recipe](../recipes/kimi-k31-4k-experimental.md).

## Interpretation and open items

At 4509, the last-slot near-tie is a demonstrated proximate cause and the all-history patch localizes the source to layer-0–5 outputs over the history. Layers 6 and later are not the source on this input. Whether the upstream error is benign noise or a defect remains unproven, and this single-position mechanism must not be generalized to every failure without population evidence.

**Open:**

- The residual after forcing the reference route and the source of the layer-7 input drift.
- The other 85 top-1 disagreements.
- The separate, unlocalized maximum |Δlogprob| position with magnitude 0.4203434. Position 18383 is worst by reference margin, **not** by |Δlogprob|.
- Full-model, generation, tool-call and cross-host behavior.

Any route-margin-aware quality contract must be prospective and must retain end-to-end quality bounds. It cannot retroactively convert this run into a pass.

Public current-state article: [Kimi-K3.1-Pro exact pod plan](https://al-engr.com/kimi-k31-exact-pod-plan.html).
