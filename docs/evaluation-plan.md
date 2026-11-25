# Evaluation protocol

## Comparisons on common worlds

Run policies against the same outcome and potential readings at budgets 0, 2, 4 and 8, using identical menus, prices, prompts and hard limits where applicable. Cross every eligible world with every budget and average within world before aggregating. Track measured output tokens for each model. For symbolic agents report evidence-only utility (γ=0) as the fair common comparison. A symbolic solver has no comparable model generation cost. Score model-only token-adjusted utility separately.

| Policy | What it measures |
| --- | --- |
| Prior-only / no tools | Stop with public prior; also evaluate base and trained model with the query action disabled |
| Random legal | Uniform over legal queries plus stop at each step, with exact posterior readout on tractable worlds. Separates random acquisition from probability formatting |
| Fixed order | Buy in ascending price order until a declared cutoff; use the same posterior readout |
| Greedy value | Compute expected one-step Brier reduction less incremental evidence cost; buy best positive option, otherwise stop |
| Exact Bayes policy | Full lookahead under the same information, prices and budget. Compute for tractable worlds and γ=0 |
| All-evidence diagnostic | Give the posterior estimator every source; label this privileged information and exclude it from budget-matched policy rankings |
| Base, SFT, SFT + RL | Identical renderer, action interface, information, effort, hard caps and evaluation decoding. Log format errors in every arm |

For acquisition-only diagnostics, replay **each** policy's public transcript through the same exact posterior estimator. For belief-only diagnostics, give all model arms identical purchased-evidence histories from a fixed held-out reference policy. These comparisons distinguish choosing a better sensor from reading the same sensor better.

## Reference solver and stopping regret

Let h be public history and b remaining credits, with unused affordable sources U and remaining purchase count k. The exact reference minimizes expected Brier plus future evidence cost. At a terminal history the minimum expected loss is S(h)=q(h)(1−q(h)). With future evidence allowed:

    Qbuy(i) = λ price(i)/8 + Σ_z P(z | h,i) V(h + (i,z), b − price(i), k−1)
    V(h,b,k) = min(S(h), min_i Qbuy(i))

With k=0 or no legal source, V=S. Marginalize observations under the known joint law including common parents. Memoize by acquired readings, remaining budget and k. Check against exhaustive policy enumeration on tiny worlds. Report rounding error from exact q versus the wire format separately. Infinite precision and γ=0 are reference conditions.

At a voluntary terminal stop report **early-stopping regret** S−V. For a decision to continue, report **late-stopping regret** max(0, min_i Qbuy(i)−S). To isolate a poor choice of source, report Qbuy(chosen)−min_i Qbuy(i). Report means by stop/continue decision, counts, and per-episode sums as separately named quantities. Report forced-budget stops and invalid episodes separately. These are conditional expected losses, so a lucky realized outcome cannot make a bad stop optimal. On intractable worlds label approximate reference values, validate their error on the exact slice and omit exact-regret claims there.

## Frozen scorecard

- **Primary:** paired change in mean R (RL minus SFT), equally weighted over preregistered structural OOD families and budgets and then across independent training seeds. Present IID and family-specific results beside the primary estimate.
- **Proper scores:** mean binary Brier and natural-log loss on final p. Clip p to [0.000001, 0.999999] for log loss only. In the all-attempts policy score give invalid outputs Brier 1 and log loss −log(0.000001). Also give valid-only scores, invalid rate, infrastructure coverage and worst/best-case coverage sensitivity. Never claim an unconditional improvement from a filtered subset.
- **Calibration and resolution:** show reliability diagrams with ten fixed equal-width bins (include p=1 in the final bin), counts, mean p, observed frequency and ECE = Σ(n_bin/n)|mean p − frequency|. Report prediction histograms and squared posterior error where exact q exists. Stratify by budget, round, prior, dependence and contradictory evidence. Intermediate beliefs are conditional on reaching that round.
- **Efficiency:** report evidence spend, calls, total sampled tokens, input tokens and wall time with distributions. Plot Brier and 0.5-threshold accuracy versus mean realized evidence cost at fixed token cap, plus Brier versus tokens at fixed evidence cap. Mark nondominated points and show budgets with common cost support. Equal caps do not imply equal spending.
- **Stopping:** include stop-at-reset, fraction consuming full budget, early/late regret, sign of net value on the final decision, and chosen-source regret. For contradictory signals measure belief change relative to the true posterior in both directions.
- **Uncertainty:** propose at least three independent fine-tuning seeds for a confirmatory comparison, with shared test worlds across arms and per-seed results. For paired intervals, resample world clusters within each fixed family, keeping budgets, phrasings and policies together. Report training-seed variation separately or use a nested seed/world bootstrap. Use a 95% interval, fixed RNG and at least 2,000 replicates. State whether inference conditions on the selected families. Pilot sizes and one training seed support exploratory reporting only.

Freeze the primary contrast and smallest effect of interest before unsealing. A proposed practical threshold is +0.01 mean reward; report both the estimate and interval relative to zero and that threshold. Use development variance to size the sealed test for the desired interval width and disclose template clustering. Do not select a budget or model after seeing test results. Incomplete compute, failed calibration or a null result belong in the final report.

## Ablations and falsification

Vary one factor per comparison, using paired worlds and matched training budgets. Remove the evidence penalty or the token penalty separately; report frontier movements under the original scoring rule. Compare SFT with RL, staged versus shuffled curriculum, fixed versus learned stopping, independent versus correlated sources, likelihood metadata present versus masked, and source names/order permuted. A masked-model arm needs an oracle conditioned only on the reduced information. Label optional post-hoc calibration as a dev-fitted transform, reporting both raw and transformed scores. Use a label-shuffled diagnostic and a duplicate-source fixture to catch hidden-label or independence mistakes. Reserve recurrence for the distinct controlled experiment in [the training plan](training-plan.md).
