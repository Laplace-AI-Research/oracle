#!/bin/sh
# Run after all six primary checkpoints have verified private exports.
set -eu
umask 077
export PYTHONPATH=src
.venv/bin/python -m laplace_oracle.evaluate
.venv/bin/python -m laplace_oracle.matched_histories
.venv/bin/python -m laplace_oracle.learned_diagnostics
.venv/bin/python -m laplace_oracle.drift
.venv/bin/python -m laplace_oracle.replay iid
.venv/bin/python -m laplace_oracle.replay ood
.venv/bin/python -m laplace_oracle.accounting
.venv/bin/python -m laplace_oracle.coverage
.venv/bin/python -m laplace_oracle.weight_audit
.venv/bin/python -m laplace_oracle.report
.venv/bin/python -m laplace_oracle.bundle
