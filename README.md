# Laplace Oracle

Can a forecaster learn when another observation is worth buying? Oracle studies evidence acquisition, probability reporting and stopping in synthetic binary worlds. A policy sees a public probability law and a menu of priced observations, then reports a probability and buys evidence or stops.

A positive 80%-accurate sensor moves a 50% prior to 80%. A second display wired to the same sensor adds no information. Oracle measures both the cost of buying that copy and errors in updating on it.

**Release status:** public release. This repository, the six model adapters and the [Oracle dataset](https://huggingface.co/datasets/Laplace-AI-Research/Oracle-Dataset), in separate Hugging Face repositories listed in the [model directory](docs/model-directory.md), are public. Code and adapters are Apache-2.0 for Laplace's rights; documentation, figures and disclosed data are CC-BY-4.0; the base model stays under its own terms and use policy. Private seed banks, raw model traces, hosted handles and account records are excluded. See the [System Card](https://laplaceresearch.org/oracle/system-card/), [release readiness](docs/release-readiness.md) and [licensing and provenance](docs/licensing.md).

## What the experiment found

- Six adapters and a shared base were evaluated on 23,408 held-out episodes. RL minus supervised training on structural holdouts was +0.01325 mean net reward across three seeds, with a 95% world-and-seed interval of [-0.00825, +0.03314]. Two pairs improved and one declined. The interval includes zero.
- The prior-only baseline outperformed every trained adapter on OOD net reward. The experiment does not establish an RL improvement across training seeds or real-world forecasting performance.
- In one positive copy-sensor diagnostic, all six adapters stopped after the first reading, yet all changed their probability when the copy was forced into the history. This is a fixed diagnostic, not a broad benchmark of correlated-evidence reasoning.

The [research report](docs/research-report.md) contains results and limitations. The [model card](docs/model-card.md), [dataset card](docs/dataset-card.md), and [model directory](docs/model-directory.md) describe training, provenance and access. [Oracle-Dataset](https://huggingface.co/datasets/Laplace-AI-Research/Oracle-Dataset) holds all five world panels and the teacher turns. Aggregate [scorecard data](docs/results/scorecard.json) accompany the figures. Full episode replay requires private artifacts.

## Run the offline fixture

Python 3.11+ is sufficient for the simulator. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install pytest==9.2.0
.venv/bin/python -m pytest -q tests/test_golden_episode.py
PYTHONPATH=src .venv/bin/python -m laplace_oracle.example public
PYTHONPATH=src .venv/bin/python -m laplace_oracle.example scoring
.venv/bin/python scripts/check-release.py
```

No credentials or model downloads are needed. The [public transcript](examples/public.json) is a scripted two-purchase example, not a sampled model response. The separate [scorer record](examples/scoring.json) intentionally reveals the fixture seed, hidden readings and labels for verification. Never send scorer fields to a policy.

For the full offline suite and pinned tokenizer checks, use the [reproduction guide](docs/reproducibility.md). The [experiment runbook](docs/experiment-run.md) describes the historical hosted study, including interruptions and private archive requirements. Hosted sampling, training and storage require separate operator authorization.

## Documentation

| Topic | Guide |
| --- | --- |
| Scientific question and objective | [Research specification](docs/research-spec.md) |
| Observation, action and scoring contracts | [Environment contract](docs/environment-spec.md) |
| Generator, partitions and leakage boundaries | [Synthetic data specification](docs/synthetic-data.md) |
| Training and evaluation design | [Training plan](docs/training-plan.md), [evaluation protocol](docs/evaluation-plan.md) |
| Provider setup and portability limits | [Tinker setup](docs/tinker-setup.md) |
| Contributions and security reports | [Contributing](CONTRIBUTING.md), [security](SECURITY.md) |

The specification documents retain proposed extensions and historical milestones. Their presence does not establish implementation or validation. Genesis integration is outside this study.
