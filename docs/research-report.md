# Laplace Oracle experiment

This report describes the completed private study. Aggregate [scorecard data](results/scorecard.json) are included; raw episode replay requires private artifacts as described in the [reproduction guide](reproducibility.md).

Primary comparison is the paired change in mean net reward after RL on structural holdouts. Larger reward is better. The preregistered practical effect is +0.010.

The six Laplace Oracle adapters form three pairs of supervised models (SFT) and their RL descendants (SFT+RL). Oracle Vega descends from Oracle Lyra, Oracle Altair from Oracle Aquila, and Oracle Deneb from Oracle Cygnus. The [model directory](model-directory.md) links every name to its checkpoint and weights.

| Panel | RL minus SFT | 95% world-cluster interval | 95% world-and-seed interval |
| --- | ---: | ---: | ---: |
| OOD | +0.01325 | [+0.00857, +0.01800] | [-0.00825, +0.03314] |
| IID | +0.00207 | [-0.00116, +0.00554] | [-0.00249, +0.00873] |

Each world is paired across checkpoints and all four budgets. Families receive equal weight. The first interval conditions on the selected seeds. The second resamples seeds as well as worlds. Both use 4,000 draws and condition on the specified family registry.

| OOD arm | Episodes | Valid | Mean reward | Brier | Credits | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini (base) | 1808 | 52.5% | -1.14332 | 0.61297 | 0.916 | 32.6 |
| Oracle Lyra | 1808 | 100.0% | -0.24938 | 0.23399 | 1.386 | 39.3 |
| Oracle Vega | 1808 | 100.0% | -0.23291 | 0.21757 | 1.381 | 39.0 |
| Oracle Aquila | 1808 | 100.0% | -0.26338 | 0.24445 | 1.714 | 45.8 |
| Oracle Altair | 1808 | 100.0% | -0.23034 | 0.21675 | 1.204 | 39.8 |
| Oracle Cygnus | 1808 | 100.0% | -0.25811 | 0.24767 | 0.914 | 33.5 |
| Oracle Deneb | 1808 | 100.0% | -0.26787 | 0.25342 | 1.295 | 38.2 |
| all evidence | 1808 | 100.0% | -0.10064 | 0.10064 | 0.000 | symbolic |
| exact | 1808 | 100.0% | -0.18166 | 0.16763 | 1.403 | symbolic |
| fixed | 1808 | 100.0% | -0.19237 | 0.16803 | 2.434 | symbolic |
| greedy | 1808 | 100.0% | -0.19292 | 0.18231 | 1.061 | symbolic |
| prior | 1808 | 100.0% | -0.21697 | 0.21697 | 0.000 | symbolic |
| random | 1808 | 100.0% | -0.21100 | 0.19702 | 1.398 | symbolic |

Symbolic utility uses zero token penalty. The all-evidence diagnostic receives every reading without acquisition charges. The machine-readable scorecard gives evidence-only model utility, all-attempt and valid-only scores, stopping regret, source-choice regret, posterior error, calibration, resource distributions and family/budget slices.

The frozen per-family evaluation counts were `{'iid': {'common': 128, 'independent': 128, 'shared': 128}, 'ood': {'switch': 226, 'xor': 226}}`.

![OOD calibration and efficiency](ood-calibration-efficiency.png)

![IID calibration and efficiency](iid-calibration-efficiency.png)

### Effects within each model pair

| Supervised model | RL descendant | IID reward change | Structural OOD reward change |
| --- | --- | ---: | ---: |
| Oracle Lyra | Oracle Vega | +0.00146 | +0.01648 |
| Oracle Aquila | Oracle Altair | +0.00652 | +0.03304 |
| Oracle Cygnus | Oracle Deneb | -0.00178 | -0.00976 |

### Structural holdout by family

| Mechanism | Worlds | RL reward change | 95% world interval |
| --- | ---: | ---: | --- |
| switch | 226 | +0.00818 | [+0.00390, +0.01254] |
| xor | 226 | +0.01833 | [+0.01004, +0.02677] |

The world-and-seed interval includes zero. These data leave the direction of the RL effect uncertain. The prior-only baseline has better OOD net reward than all six trained adapters, including Oracle Altair. The all-evidence row is a privileged diagnostic with free observations, not a deployable acquisition baseline.

## Duplicate-reading diagnostic

These fixed English-language histories use a 0.500 prior and a positive 80%-accurate sensor. The exact posterior is 0.800 both before and after purchasing its copy. The structural training panel expresses laws with conditional probability tables. Every model receives the instruction that a copied reading provides no new evidence. The fixture measures whether models apply this rule to both purchasing and probability reporting.

| Checkpoint | Action after A | Report after A | Report after forced A and B |
| --- | --- | ---: | ---: |
| Inkling 2 Mini (base) | query B | 0.8 | 0.8 |
| Oracle Lyra | stop | 0.667 | 0.889 |
| Oracle Vega | stop | 0.714 | 0.889 |
| Oracle Aquila | stop | 0.8 | 0.905 |
| Oracle Altair | stop | 0.667 | 0.8 |
| Oracle Cygnus | stop | 0.727 | 0.941 |
| Oracle Deneb | stop | 0.8 | 0.941 |

## Development selection and secondary controls

| Seed | Selected quarter | Learning rate | Valid episodes | Mean reward |
| ---: | ---: | ---: | ---: | ---: |
| 173 | 3 | 0.0002 | 100.00% | -0.176711 |
| 271 | 3 | 0.0002 | 100.00% | -0.179988 |
| 389 | 4 | 0.0002 | 100.00% | -0.177328 |

With identical training examples, seed, learning rate and update count, the staged full-epoch checkpoint averaged -0.181877 on development. The shuffled checkpoint averaged -0.178305. This comparison uses one seed.

The information-control records compare fixed histories under supplied versus hidden sensor fidelity and permuted source names. The hidden-fidelity reference integrates over the stated prior. The scorecard also rescores fixed trajectories with each of the evidence and token penalties removed separately. A variable-loop model was outside the verified free-tier runtime.

Each bootstrap conditions on the two held-out mechanisms. Template dependence, sample size and differences across the three fine-tuning seeds constrain generalization. Tinker disabled reimporting external adapters for the experiment account. The downloaded adapters were verified by checksum. Hosted sampling and optimizer restore were exercised separately.

## Belief reporting on identical held-out histories

A fixed reference policy buys the cheapest affordable source once at budget four. The policy reports the pre-purchase prior in the public history. The seven model arms then see identical public prompts on the first 16 worlds per family. All-attempt error assigns one to invalid output.

| OOD arm | Valid forecasts | Valid posterior MSE | All-attempt error |
| --- | ---: | ---: | ---: |
| Inkling 2 Mini (base) | 24/32 | 0.031139 | 0.273354 |
| Oracle Vega | 32/32 | 0.031642 | 0.031642 |
| Oracle Altair | 32/32 | 0.028203 | 0.028203 |
| Oracle Deneb | 32/32 | 0.107141 | 0.107141 |
| Oracle Lyra | 32/32 | 0.074359 | 0.074359 |
| Oracle Aquila | 32/32 | 0.071875 | 0.071875 |
| Oracle Cygnus | 32/32 | 0.089129 | 0.089129 |

## Verification and resources

Independent offline replay reconstructed 23,408 held-out model episodes and 873,764 generated tokens. The private frozen model directory and archive include the sampler paths, optimizer states, token receipts and local weight checksums.

At the end of the experiment, before migration to Hugging Face, the account retained 74 checkpoints totaling 7.309 GB. At the provider's gross storage rate of $0.10/GB-month, the projected recurring amount was $0.73/month. This estimate precedes credits and invoicing.

After the six private Hugging Face backups passed fresh download and checksum checks, Laplace removed 62 intermediate or redundant Tinker checkpoints and retained the six final hosted samplers and six optimizer states (1.253 GB).
