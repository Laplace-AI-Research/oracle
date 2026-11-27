# Artifact cards and release conditions

Fill these records from immutable run artifacts as they become available. The tables below are card templates. The completed candidate cards are [model-card.md](model-card.md) and [dataset-card.md](dataset-card.md); the selected distribution scope is in [release-readiness.md](release-readiness.md). Distinguish measured values, derived values, unknowns and design choices explicitly.

## Dataset card

| Field | Record |
| --- | --- |
| Identity and purpose | Dataset name/version, generator commit, creation date, maintainer, manifest SHA-256; budgeted synthetic binary forecasting |
| Generative law | DAG families, priors and CPTs, noise, shared parents, dependency assumptions, target generation and observation prices |
| Composition | Instance counts by family/split/difficulty, prevalence, budgets, invalid/filtered counts and breakdown of teacher types |
| Boundaries | Public fields and scorer-only fields, seed custody, pre-training overlap limitations, canonical family and near-duplicate audit results |
| Reproduction | Dependency lock, seed-derivation scheme, command to regenerate a public fixture, private verification procedure for sealed shards |
| Intended use and limits | Simulated observational decisions; evidence about structural generalization only on tested families. Include known generator shortcuts |
| Distribution | Author, provenance and license decisions for generator, templates and data independently; what can be shared without consuming the test set |

## Model card

| Field | Record |
| --- | --- |
| Identity | Distinguish base, SFT and RL snapshots. Record provider, exact Tinker ID, base revision if exposed, time, adapter rank/targets, tokenizer, chat renderer, reasoning mode, and model/optimizer configuration |
| Training | Dataset manifest, counts and seeds, objective and normalizers, masks, curriculum, hyperparameter selection, checkpoints, discarded runs and aggregate token ledger |
| Evaluation | Sealed split digests, baselines, fixed caps, decoding, results with paired intervals and per-seed scores. Include invalid/timeout rates, calibration, costs, stopping and failure examples |
| Artifact status | Hosted resume, sampler artifact, downloaded files, checksums, reload result, runtime, numerical tolerance and evidence of parity. Mark each unavailable fact unknown |
| Use and limits | Synthetic research only; describe failures with correlated evidence, shifted priors, long horizons and malformed observations where measured. No claims about real-world forecast accuracy |
| Terms and access | Base license and notices, provider policy references, Laplace artifact licensing decision, owner-approved recipients and private storage location. Exclude credentials and signed URLs |

## Genesis interface and safe reuse

A future Genesis consumer can render the public observation, listed tools, probabilities, evidence receipts, costs and stop reason from a versioned replay. Use opaque per-episode source IDs and replay schemas. Keep seeds, hidden state and future readings behind the simulator. A Python simulator and a UI should produce the same ledger for the same public action sequence. Do not add live web tools, shell execution or open-ended function dispatch to this protocol. Tool results are untrusted structured observations; a string inside one cannot grant capabilities or change prices.

Any demonstration should use a fresh synthetic example with the measured policy version or clearly identify a scripted trajectory. Before sharing any artifact, complete the applicable card, inspect redacted traces, verify private backups and licensing, and obtain explicit release authorization from the owner. The first deliverable is a private research archive.
