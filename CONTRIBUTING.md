# Contributing

Keep additions small, reproducible and honest about scope.

## Required for a result

1. Name the exact model revision, engine revision, host class and numeric settings.
2. Freeze inputs, thresholds and stop conditions before reading the result.
3. Retain machine-readable receipts and enough logs to reproduce the calculation.
4. State the tested layers, positions, prompts and hosts. Do not expand the claim later in prose.
5. Include a negative control when the test is expected to detect a fault.
6. Leave failed gates failed. Root-cause explanation is not a waiver.

## Do not include

- Credentials, tokens, private IPs, hostnames, GPU UUIDs or personal paths.
- Model weights, full logits, large captures or generated datasets better served by a release artifact.
- Smoke-only evidence presented as production evidence.
- Thresholds chosen because they make a measured failure pass.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Run the tests from a fresh clone before submitting a change.
