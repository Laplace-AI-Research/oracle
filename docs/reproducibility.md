# Reproducing Oracle

## Offline simulator

The README commands exercise the standard-library simulator with pytest on Python 3.11+. The 50 golden-episode cases verify parsing, deterministic replay, public/private separation, scoring and dependent versus independent sensor posteriors. They do not measure a trained model.

## Full offline suite

The historical study environment uses Python 3.13 and the exact versions in `study-requirements.txt`. NumPy 2.5.5 requires Python 3.12+, so this environment is distinct from the simulator's Python 3.11 minimum.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r study-requirements.txt
.venv/bin/python scripts/fetch-tokenizer.py
.venv/bin/python -m pytest -q
.venv/bin/python scripts/check-release.py
```

Fetching uses public assets at one immutable revision and checks all four SHA-256 values. It does not call Tinker. The test suite mocks hosted operations; tokenizer tests require the downloaded files. `study-requirements.txt` is a historical environment freeze without wheel hashes or a guarantee of compatibility on every platform. The study was exercised locally on macOS with Python 3.13. The committed workflow also checks Linux; use the actual pushed revision's workflow results to establish that status.

## Published results and private replay

The aggregate scorecard in `docs/results/scorecard.json` permits inspection of the report and plots. It cannot reconstruct individual trajectories. [Oracle-Dataset](https://huggingface.co/datasets/Laplace-AI-Research/Oracle-Dataset) publishes the exact panel files and teacher turns; each world record's seed root rebuilds its law, readings and label with `laplace_oracle.benchmark.network`. Full original-result reproduction also needs the evaluation freeze, recorded model outputs, token receipts and tokenizer, under ignored `artifacts/experiment-v1/`. The original source snapshot digest is recorded in `docs/results/provenance.json`. The public staging history starts separately at `849b016`; the historical research revision alone does not identify the complete executed working tree.

In a separate copy of those private artifacts, using this source and the pinned study environment:

```sh
export PYTHONPATH=src
.venv/bin/python -m laplace_oracle.replay iid
.venv/bin/python -m laplace_oracle.replay ood
.venv/bin/python -m laplace_oracle.analysis
```

Replay verifies world/budget/arm coverage, public prompts against recorded token IDs, terminal scores and token accounting. Analysis checks immutable aggregate outputs. It makes no provider request and does not prove provider identity or independently reproduce training. The staging audit runs these checks against local private artifacts. Those artifacts are not distributed by this repository.

## A new study

`scripts/prepare-study.sh` downloads dependencies/assets and builds new panels, baselines, demonstrations, audits and design artifacts. Without the original root banks it generates new worlds. It is not a way to recreate the original results from public files alone. `scripts/finish-study.sh` includes hosted evaluation and is not an offline test command. Do not run hosted entry points without separately approving access, cost and retention. Historical free-tier identifiers and storage rates are observations from the study, not current pricing promises.
