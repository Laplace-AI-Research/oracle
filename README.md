# Laplace Oracle

Can a forecaster learn when another observation is worth buying? Oracle is a private LoRA post-training study on Thinking Machines Inkling 2 Mini. In a synthetic world, the policy sees a prior and a menu of priced observations. Each turn it reports a probability and either buys evidence or stops. The simulator knows how the world was generated, so we can score both the final forecast and the decision to keep investigating.

For example, a sensor with 80% accuracy moves a 50% prior to 80% after a positive reading. A second display wired to that same sensor adds no information. A policy that buys the duplicate or updates to 94% has made a measurable mistake even if it predicts the right outcome.

**Measured results.** Six Inkling 2 Mini adapters completed training and 23,408 frozen evaluation episodes across seven model arms. On the two structural holdouts, RL changed mean reward by +0.01325 across three seeds. The 95% interval resampling worlds and seeds was [−0.00825, +0.03314]. Two pairs improved and one declined. In the positive copy-sensor fixture all six models declined the second purchase, yet all changed their forecast when explicitly shown the duplicate. The exact posterior is 0.800 after either history.

The [research report](docs/research-report.md) gives the paired results and limitations. The [model directory](docs/model-directory.md) links to the six private Hugging Face weight repositories. The [run instructions](docs/experiment-run.md) describe hosted inference and offline replay.

Run the fixture with Python 3.11+ and pytest from the repository root. The example commands use only the Python standard library.

```sh
python -m pytest -q tests/test_golden_episode.py
PYTHONPATH=src python3 -m laplace_oracle.example public
PYTHONPATH=src python3 -m laplace_oracle.example scoring
```

The checked-in [public transcript](examples/public.json) buys both sources to expose the duplicate. The [private scoring record](examples/scoring.json) contains the seed, potential readings, exact posteriors, byte-token receipts and realized reward.

| To do this | Read |
| --- | --- |
| Start a fresh Codex session | [Agent instructions](AGENTS.md) and [milestones](docs/milestones.md) |
| Understand the hypothesis, objective and accounting | [Research specification](docs/research-spec.md) |
| Build the first executable episode | [Environment contract](docs/environment-spec.md) |
| Generate worlds, split families and replay data | [Synthetic data specification](docs/synthetic-data.md) |
| Construct demonstrations and train a policy | [Training plan](docs/training-plan.md) |
| Compare policies and audit stopping | [Evaluation protocol](docs/evaluation-plan.md) |
| Check hosted model access and artifact portability | [Tinker setup](docs/tinker-setup.md) |
| Document a dataset, model or potential Genesis handoff | [Artifact cards and release conditions](docs/cards-and-release.md) |

Genesis could later consume the versioned observation, action and replay records. Its integration is outside this study.
