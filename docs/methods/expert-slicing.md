# Expert slicing and SiTU checks

Expert slicing can preserve the published quant format, but only if the layout and arithmetic contracts are explicit. The slicing and fixed-order reduction contract here is credited to [Ash Hart's TensorFold](https://github.com/ashhart/TensorFold).

## Contract

1. Preserve packed codes, scales and global scales; do not requantize.
2. Align input cuts to the quant group size (16 for the K3 NVFP4 case, 32 for K3.1 MXFP4).
3. Return fp32 partials from every worker in the K3.1 contract. The earlier K3 work found BF16 partials with a fixed-order FP32 sum sufficient; use the contract for the model under test rather than generalizing either rule.
4. Add partials in a fixed order and round once at the end.
5. Reject missing, duplicate, stale or wrong-content partials; never substitute zero.
6. Verify scale inverse, slicing and re-swizzle against an independent decoder.

## Activation is part of the model contract

Kimi-K3 uses SiTU with model-specific constants, not a generic SiLU. A sliced path that calls the default activation can look plausible while computing the wrong expert. Check the activation name and constants in the actual kernel, not only the output cosine.

## Required tests

- Whole expert versus slices at several k values and row shapes.
- Early and late layers with real weights.
- Repeated calls, graph/eager transitions and eager-after-capture.
- Memory poison and cache-lifetime checks.
- Negative controls for activation, scale layout and partial ordering.
- Record the actual kernel path; fail on silent fallback.

A fixed reduction tree removes reduction-order drift. It does not make a nondeterministic expert kernel deterministic.
