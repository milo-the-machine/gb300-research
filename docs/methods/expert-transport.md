# Expert transport evidence

Transport results need the same scope discipline as numerical results.

## Measured K3.1 test-head result

The serialized eight-Spark C transport completed:

- 10,000,000 rounds and 80,000,000 atoms.
- Zero bad atoms.
- p50 `184.672 µs`, p99 `244.577 µs`, p99.9 `252.193 µs`, p99.99 `300.849 µs`.
- Maximum `4,638.382 µs`; 587 rounds above 400 µs and three above 1 ms.
- No relevant NIC counter deltas.

This passed the pre-registered p50 ≤250 µs and p99 ≤400 µs target for the serialized test-head mesh.

## What it does not prove

- Loaded in-engine latency or throughput.
- Concurrent traffic with other models or tenants.
- Cross-architecture execution.
- Attribution of the three >1 ms rounds to a specific host or phase.
- Production readiness.

## Next controls

Attribute tail rounds by host and phase, then run the same protocol inside the engine under load. Keep correctness faults explicit: a late, missing or malformed partial is an error, never a zero-filled contribution.
