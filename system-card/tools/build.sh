#!/usr/bin/env bash
# One-command offline build of the Laplace Oracle System Card from the public-safe snapshot.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; OUT="$HERE/../output/system-card"
QUARTO="${QUARTO:-quarto}"; PY="${PYTHON:-python3}"
cd "$HERE"
"$PY" tools/validate_inputs.py data
"$PY" tools/build_tables.py data _generated/tables
"$PY" tools/build_figures.py data _generated/figures
mkdir -p "$OUT/figures"; cp _generated/figures/*.svg "$OUT/figures/"
"$QUARTO" render oracle-system-card.qmd --to typst
"$QUARTO" render oracle-system-card.qmd --to html
"$PY" tools/html_a11y.py "$OUT/laplace-oracle-system-card-v1.0.html"
echo "built $OUT/laplace-oracle-system-card-v1.0.pdf"
