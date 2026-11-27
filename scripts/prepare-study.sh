#!/bin/sh
# Run from the repository root. Tokenizer files come from the pinned public base.
set -eu
umask 077
uv venv --python 3.13 --allow-existing .venv
uv pip install --python .venv/bin/python -r study-requirements.txt
.venv/bin/python scripts/fetch-tokenizer.py
export PYTHONPATH=src
.venv/bin/python -m laplace_oracle.panels
.venv/bin/python -m laplace_oracle.baselines
.venv/bin/python -m laplace_oracle.demonstrations
.venv/bin/python -m laplace_oracle.audit
.venv/bin/python -m laplace_oracle.design
.venv/bin/python -m pytest -q
