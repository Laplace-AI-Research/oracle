# Laplace Oracle System Card

Version 1.0. Source for the PDF and semantic HTML companion published at https://laplaceresearch.org/oracle/system-card/.

## Build

Requires Quarto 1.7.32, which bundles Typst 0.13.0 at `bin/tools/<arch>/typst` and uses it unless `QUARTO_TYPST` is set; poppler-utils 22.02; and Python 3.12 with `requirements.txt`. `tools/receipt.py` records the exact executables, versions and hashes and stops if a version check fails or installed packages differ from the pins. Installing these needs network access once; the build and checks then run offline.

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
QUARTO=quarto PYTHON=.venv/bin/python tools/build.sh    # validate inputs, tables, figures, PDF and HTML companion
PYTHON=.venv/bin/python tools/verify.sh                 # claims, fonts, metadata, links, HTML, disclosure, page images
QUARTO=quarto PYTHON=.venv/bin/python .venv/bin/python tools/receipt.py   # both, plus build-receipt.json
```

Where the private study records exist, set `PRIVATE_DIR=<artifacts/experiment-v1>` for `verify.sh` to re-derive the snapshot and confirm it is byte-identical; the private digests are written outside the package.

Outputs in `../output/system-card/`: `laplace-oracle-system-card-v1.0.pdf` and the semantic HTML companion `laplace-oracle-system-card-v1.0.html` (structural checks only; not screen-reader or contrast tested).

## What verification proves

- Table cells: each equals an independent re-derivation from the snapshot by key, and its row label and values appear in order on one line of the PDF.
- Figures: every plotted value equals the snapshot value for that arm and metric.
- Prose: each registered number appears in a sentence that also names its arm, metric or panel. This is co-occurrence, not a check of meaning.
- Private-record values (four) are checked for presence in context; their source and digest are in the register.
- Swapping two table cells, two PDF row values or one prose value each makes the check fail.

## Layout

- `oracle-system-card.qmd`: editable source for the PDF and HTML.
- `template/`: reusable Laplace Research system card template (Typst cover, running header, callouts, key facts, tables; HTML stylesheet).
- `data/`: public-safe aggregate snapshot. Regenerate with `tools/make_snapshot.py PRIVATE_EXPERIMENT_DIR data`.
- `tools/`: snapshot, provenance, validation, table, figure, claim and receipt scripts.
- `claim-register.csv`: every checked value with snapshot key, snapshot and private-source digests, unit, denominator and transformation.
- `assets/`: website brand marks and OFL fonts (static instances of Inter, Newsreader, Geist Mono).

## For the next system card

Copy `template/`, `_quarto.yml`, `assets/` and `tools/build.sh`, `verify.sh`, `receipt.py`. Replace the QMD, the snapshot script and the table, figure and prose specifications in `tools/verify_claims.py`.
