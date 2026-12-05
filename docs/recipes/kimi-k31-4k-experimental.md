# Kimi K3.1-Pro: experimental 4K eight-Spark recipe

**Status:** experimental, single-stream research runtime. Not a production serving lane.

## Configuration

- Official MXFP4 checkpoint, revision `6d0a0202956796543364d666ab19c6ad1a494ee1`.
- Eight DGX Sparks, one model layer per host, fp32 Segment transport.
- Context cap: **4,096 tokens including generated output**. Reject requests above the cap.
- PyTorch CUDA and cuDNN TF32 disabled; float32 matmul precision `highest`.
- GPU lm_head with TF32 disabled.
- One active request, enforced by a nonblocking lock.
- Reset all sessions between requests; ignore SIGPIPE so client cancellation does not kill a host.

## Evidence

- 4K per-token comparison: zero top-1 flips; mean |Δlogprob| `2.436e-6`, maximum `2.670e-5`.
- Drop-1024 control: zero flips across 4,096 rows; original position-4509 content at 3485 has Δlogprob `2.861e-6`.
- Top-of-window generation: 296/296 tokens match with TF32 off.
- TF32-on reproduces the token-212 divergence.
- Self-repeat: 8/8 token- and per-step-logit-identical.
- Tool/JSON prompts: 4/4 exact.
- Over-cap and concurrent requests reject.
- Post-cancel tokens and logits match a fresh baseline.
- Clean-directory reproduction matches tokens and per-step logits.

## Measured performance

| Prompt tokens | TTFT |
|---:|---:|
| 32 | 5.74 s |
| 300 | 48.95 s |
| 1,024 | 174.73 s |
| 3,800 | 671–676 s |
| 4,095 | 728.90 s |

Decode: 1.79–1.96 tok/s. Eight server RSS values totaled 72.61 GiB during the top-of-window run. TF32-off showed no throughput cost within noise.

## Open residual

At 8K with TF32 off, the sparse 4509 spike remains: max |Δlogprob| `0.192974`. Controls show it is position/length-dependent, not content-dependent; root cause is not identified. **Do not use this recipe beyond 4,096 tokens or deploy it as a production lane.**
