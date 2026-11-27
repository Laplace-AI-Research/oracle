# Oracle dataset card

Oracle v1 is a private synthetic benchmark for budgeted binary forecasts. Worlds are generated locally by `benchmark.py` and `panels.py`; exact rational reference targets come from `reference.py`. No scraped corpus or external outcome dataset supplies these labels.

| Partition | Generated worlds | Families | Evaluated worlds |
| --- | ---: | --- | ---: |
| Supervised training | 2,000 | independent, shared, common | Not a held-out evaluation |
| RL training | 512 | independent, shared, common | Not a held-out evaluation |
| Development | 256 | independent, shared, common | Model selection only |
| IID | 384 | 128 each: independent, shared, common | 384 |
| Structural OOD | 512 | 256 each: switch, XOR | 452, 226 per family |

The frozen evaluation uses four budgets (0, 2, 4, 8), seven model arms and common worlds across arms: 10,752 IID and 12,656 OOD episodes. The 3,315 supervised turns contain 76,476 target tokens. Counts above come from the local experiment manifest and freeze, checked during staging.

The generator varies priors, conditional tables, fidelity, prices, labels and ordering. Separate private root banks define each partition. The panel builder rejects duplicate instance IDs and parameterized laws and checks structural OOD topology separation. Public observations contain the probability law, limits and purchased history. Seeds, hidden state, future readings, reference posteriors and realized labels stay with the scorer. The checked-in fixture scorer record is intentionally disclosed for this toy example only.

Exact reproduction of the original panels requires the private roots, manifest and recorded outputs. Generating fresh roots produces a new experiment. The disclosed fixture and aggregate data in this candidate use CC-BY-4.0 for Laplace's rights. The original private dataset and roots are excluded and receive no distribution grant here. See [licensing](licensing.md).

Limitations include a small fixed family registry, short binary tasks, explicit law disclosure, template shortcuts and unknown overlap with base-model pretraining. These data do not establish performance on natural language forecasting, causal interventions or real-world evidence. Sealed instances are excluded from this candidate and must not be described as an available public dataset.
