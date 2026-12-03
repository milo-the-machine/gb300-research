# MoE route-margin validation

An MoE router can be numerically correct and still choose a different expert when its input differs slightly. The sensitive point is usually the cut between the last selected expert and the first excluded one.

## Adjusted score

For raw router logit $x_e$ and correction bias $b_e$, the selection score used in the K3.1 case is

$$s_e = \sigma(x_e) + b_e.$$

Selection uses the adjusted score; the expert weight can still come from the unadjusted sigmoid. Check the engine rather than assuming both use the same value.

The cut margin is

$$m = s_{(k)} - s_{(k+1)},$$

where $s_{(k)}$ is the last selected adjusted score. If $|m|$ is smaller than the input-driven score difference, exact route identity is not a realistic requirement.

## A useful gate

A prospective route-margin gate should include all of these:

1. Exact route IDs above a frozen margin threshold.
2. Below the threshold, only the pair straddling the cut may differ.
3. Both expert scores on the implementation under test must agree with the reference within a frozen tolerance.
4. Exact tie-breaking on identical inputs remains strict.
5. Injected-reference-route outputs must meet the numeric tolerance independently of routing.
6. Excused flips are capped and checked for directional or per-expert bias.
7. End-to-end KL, logprob and generation quality are still measured.

The margin threshold belongs to a drift-budget analysis over the reference distribution. Do not derive it from the one failure you want to excuse.

## Decisive controls

- Dump both experts' adjusted scores on the reference and on the implementation under test.
- Force the reference route at the first divergent layer. The large output difference should collapse if no second fault exists.
- Compare downstream layers with reference inputs injected; a route flip otherwise contaminates every later comparison.
- Keep the original strict failure on record. A revised contract applies only to later runs.

`tools/route_margin.py` implements the adjusted-score calculation and deterministic score-descending/index-ascending selection for small one-dimensional analysis arrays. It uses float64 and flat top-k; that is an analysis convention, not a claim about an engine's fp32, `torch.topk`, or group-limited router behavior. K3.1 was checked as flat top-16 in this case.

Selected weights are renormalized over the selected set, so one expert swap changes both an expert output and every selected weight.
