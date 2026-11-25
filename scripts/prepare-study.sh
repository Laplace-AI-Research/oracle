#!/bin/sh
# Run from the repository root. Tokenizer files come from the pinned public base.
set -eu
umask 077
uv venv --python 3.13 --allow-existing .venv
uv pip install --python .venv/bin/python -r study-requirements.txt
tok=artifacts/experiment-v1/tokenizer
mkdir -p "$tok"
base=https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/c9d028302cd0f035fdf8e7e91f089a4ce94d2195
for asset in tokenizer.json chat_template.jinja tokenizer_config.json special_tokens_map.json
do
    if [ ! -s "$tok/$asset" ]; then
        curl -fsSL --retry 2 "$base/$asset" -o "$tok/$asset.part"
        mv "$tok/$asset.part" "$tok/$asset"
    fi
done
export PYTHONPATH=src
.venv/bin/python -m laplace_oracle.panels
.venv/bin/python -m laplace_oracle.baselines
.venv/bin/python -m laplace_oracle.demonstrations
.venv/bin/python -m laplace_oracle.audit
.venv/bin/python -m laplace_oracle.design
.venv/bin/python -m pytest -q
