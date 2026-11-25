# Research specification

**Primary question.** Under matched evidence budgets, can RL after supervised fine-tuning improve expected net utility over SFT alone on unseen causal structures? Secondary questions concern calibration after contradictory observations, selection of informative sources and stopping when another purchase has negative expected value. The unit of analysis is a world instance played under a declared budget. The binary target is the sampled event Y. Synthetic generalization supports claims only within the documented generator and shifts.

## Reward and units

For a valid stop with reported probability p ∈ [0,1] and binary realization y, define B = (p − y)². Use the single-event binary Brier convention. E is cumulative evidence price in integer credits. T is the sum of *all sampled output token IDs* in the episode, including reasoning, action syntax, delimiters and discarded/truncated completions returned by the sampler. Input, cached prefill and tool response tokens go in separate usage counters. Use a renderer that exposes sampled IDs or mark the run ineligible for the primary token-adjusted comparison.

    R = −B − λ E / 8 − γ T / 512

The proposed reference scales are 8 credits and 512 generated tokens per episode. Hold these constants across experimental budgets so buying a one-credit reading always has the same marginal penalty. The initial primary design uses λ = 0.08, γ = 0.02, budget caps of 0, 2, 4 and 8 credits, a total cap of 512 sampled tokens and at most eight purchases. Freeze or revise these choices using development data before scoring a sealed split. For y=1, p=0.8, E=2 and T=128, R = −0.065. Treat this as a unit test. Monetary cost has its own ledger.

At a fixed history with event probability q, expected Brier is q(1−q) + (p−q)². Reporting q uniquely minimizes it. Expected reduction in optimal Brier after a query is the variance of the updated posterior conditional on the current history. Subtract the incremental acquisition and generation costs to decide if continuing is worthwhile. Multiple queries can have joint value even if neither greedy purchase pays off. See the dynamic program in [evaluation](evaluation-plan.md).

## What can go wrong

| Failure mode | Control or falsification |
| --- | --- |
| Short or malformed answers avoid cost | Use bounded generation and a deterministic invalid terminal score below every valid return. Preserve the whole denominator. |
| Intermediate forecasts become a second source of reward | Score the terminal forecast once. Log per-turn beliefs for diagnostics and supervise truthful reports in SFT. Terminal reward alone does not establish intermediate calibration. |
| Number formatting makes some probabilities cheaper | Fix the wire precision at three decimals. Audit tokenizer lengths across values and repeat the reporting comparison with γ=0. Token cost can perturb strict propriety when report length depends on p. |
| ECE improves by predicting the base rate | Report raw proper scores, resolution, posterior error and sharpness with ECE. Compare against the prior-only baseline. |
| Verbosity or hidden compute masquerades as information efficiency | Count raw generated tokens before parsing. Fix effort/loop settings and decoding across model arms. Publish input/output and empirical latency separately. |
| A policy learns to read seeds, IDs or label-correlated template words | Projection and permutation tests, label-shuffled controls, canonical family splits and artifact scans precede training. |
| A policy overbuys or always stops | Include zero-value duplicates, valuable cheap sources and expensive weak ones. Report utility, cost distribution, immediate-stop rate and stopping regret separately. |

Use world names and measurements with no external referents. V1 supports observational decisions in synthetic binary worlds. No human data, real forecasting benchmark or live external tools enter the primary claim.
