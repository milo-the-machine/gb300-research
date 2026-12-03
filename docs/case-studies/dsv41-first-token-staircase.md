# Case study: DSV4.1 eager-step fixed cost

**Status:** measured, reduced and partly avoided on the GB300 DSV4.1-Flash serving lane. Pg67c is the promoted result; requests above 256 uncached tokens still run eagerly.

## Finding

The lane's original capture ladder topped out at 256 rows. Larger prefill steps ran eagerly and paid a fixed ~80–90 ms penalty. The mechanism was **per-dispatch host latency in the Python path**, not GPU arithmetic or scheduler CPU starvation:

- About 150 torch-level operations per layer forward.
- Approximately 3.10 ms per layer, or 124 ms across 40 layers.
- Attention accounted for 53% of a layer forward and the expert-routing hook for 33%.
- The eager path used less host CPU than the captured path, 0.057 versus 0.077 core-seconds per request, ruling out the proposed scheduler-starvation explanation.

## Fixes that landed

| Change | Measured effect | Disposition |
|---|---:|---|
| F1a routing-glue fusion | −5.0 ms per eager step | Promoted as Pg67a |
| PF1 FlashInfer call plan | −18.33 ms per eager step, pooled across four cells | Promoted as Pg67b |
| Single 384-row graph rung + utilization pin 0.9531 | Requests with ≤256 uncached tokens run captured at ~43–53 ms instead of ~100 ms eager | Promoted as Pg67c |

The first larger three-rung variant was rejected by the pre-registered KV bar and rolled back. A second three-rung attempt with the utilization pin failed a different free-space proxy bar (11.83 versus 12.0 GiB). The single-rung-plus-pin variant passed and was promoted. This is why “bigger captures were rejected” is too broad: **the three-rung variants were rejected; rung 384 shipped**. Requests above 256 uncached tokens still run eagerly at 99.5–104.2 ms, so a substantial residual remains for those turns.

## Remaining limits

- The first-token cause is supported by both a profile and three interventions. The decode cause remains unproven because decode runs captured.
- The published Flare C32 gap was corrected to **1.47×** on like-for-like load, not 2.16×.
- A separate ~575 ms head-of-line block after cold large-prefix builds was found; it is not explained by the eager-step fix.

Receipts: [the eager-step fixed cost](https://al-engr.com/gb300-eager-step-fixed-cost.html) and [three fixes in one day](https://al-engr.com/gb300-three-fixes-one-day.html).
