# Case study: Kimi-K3 SiTU and expert slicing

**Status:** measured canaries on the Station / RTX path. This is not a completed eight-Spark serving result.

## Finding

The direct sliced expert path initially evaluated **SiLU**, while Kimi-K3 uses **SiTU** with model-specific constants. A direct-SiTU patch corrected the partition path:

- Partition cosine approximately 0.999977–0.999980 with norm ratios near 1.
- Bit-exact repeats on the direct-micro slice canary.
- Corrected slice benchmark minimum cosine 0.995241 and k=4 sum cosine 0.999997.
- Sliced bank records preserved the exact down-scale inverse/slice/re-swizzle contract and SHA-256 identity.

The whole-expert path remained structurally nondeterministic. A newer FlashInfer/B12x whole-expert candidate passed parity after its own SiTU patch but was 4.6–15.6% slower than the control.

## Reusable lesson

A partition test can be mathematically close and still run the wrong activation. Check the model's activation and constants explicitly, then test scale layout, graph/eager transitions, memory poison and repeated calls. A fixed reduction order cannot repair a nondeterministic expert kernel.

Public results: [Kimi-K3 optimization first results](https://al-engr.com/kimi-k3-optimization-first-results.html).
