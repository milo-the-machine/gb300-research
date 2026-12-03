# Determinism and parity controls

Byte identity is a useful first gate, but it is not the only useful result. When it fails, localize the first differing operation before deciding whether the difference is harmful.

## Reference design

1. **Freeze the execution path.** Record engine and model revisions, dtypes, chunk size, attention/state settings and expert residency. A reference that changes CPU/GPU residency between runs is not a stable reference.
2. **Repeat the reference.** Prove self-determinism before comparing another implementation.
3. **Compare matching scope.** An eight-layer pilot needs an eight-layer reference with the same weights, positions and output head.
4. **Localize top-down.** Compare final logits, then per-layer hidden states, then routes and expert outputs. The first divergent layer is more useful than a global error average.
5. **Inject the reference operation.** Feeding the reference route or hidden state back into the candidate separates selection differences from arithmetic differences.

## Stateful chunking

A checkpoint of output logits is not a checkpoint of engine state. In the K3.1 engine this includes KV cache, KDA/MLA state and expert-tier residency; other engines have different state. On resume, either restore the complete engine state or replay every preceding chunk. Skipping a saved output chunk while leaving the server at position zero produces a state-position mismatch.

Chunk-size changes also require care. A valid chunk-invariance test preserves the full prefix and changes only the grouping of work. Resetting context at a new window confounds chunk boundaries with missing history.

## Instrumentation control

Run a short pair with tracing on and off. The outputs must be byte-identical before a long instrumented run. Route traces need explicit flushing if the evidence must be read while the server remains alive.

## Shift tests

A position-offset test must preserve the complete prefix. Changing the window start and discarding earlier tokens tests a different context, not merely a different boundary alignment.

## Mapping to vLLM-class engines

The same controls apply to batch composition, BF16 versus FP32 execution, tensor-parallel reduction order, prefix caching and chunked prefill. Freeze one variable at a time, compare matching request state, and treat cache hits as part of the execution path rather than as transparent optimization.

## Reporting

Report strict and conditional results separately:

- **Strict:** byte or token identity.
- **Conditional:** attributed numerical differences within frozen quality bounds.
- **Open:** missing coverage, an unresolved hard stop, or a control that has not run.

Do not relabel a failed strict gate as a pass because the conditional explanation looks benign.
