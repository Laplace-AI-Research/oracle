"""Build the six named adapter directories for private download."""

import json
import os
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile

from .archive import inventory
from .hosted import file_digest
from .learning import MODEL
from .panels import HOME, save
from .report import named_models, read


def build():
    models, _ = named_models(read(HOME / "evaluation-freeze.json"), inventory())
    output = HOME.parent / "oracle-model-family.zip"
    receipt = output.with_suffix(".sha256.json")
    if receipt.exists():
        previous = read(receipt)
        if file_digest(output).hex() != previous["sha256"]:
            raise ValueError("download differs from verified archive")
        return previous

    catalog = []
    files = {}
    for model in models:
        name = model["display_name"]
        for filename, info in model["files"].items():
            files[f"{name}/{filename}"] = (
                HOME / model["local"] / filename,
                info["sha256"],
            )
        catalog.append(
            dict(
                name=name,
                checkpoint=model["name"],
                evaluation_arm=model["evaluation_arm"],
                hosted_sampler=model["hosted"]["sampler"],
                optimizer_state=model["hosted"]["state"],
                files=model["files"],
            )
        )
    for p in sorted((HOME / "tokenizer").iterdir()):
        if p.is_file():
            files[f"tokenizer/{p.name}"] = (p, file_digest(p).hex())

    card = [
        "# Oracle model family",
        "",
        "| Supervised model | RL descendant |",
        "| --- | --- |",
    ]
    for parent, descendant in zip(models[::2], models[1::2], strict=True):
        card.append(f"| {parent['display_name']} | {descendant['display_name']} |")
    card += [
        "",
        f"Six rank-16 adapters trained on `{MODEL}`. Each named directory contains the PEFT configuration and adapter weights. The manifest maps the name to its hosted sampler, optimizer state, and file checksums.",
        "",
        'Run a fresh private hosted example from the study checkout with `PYTHONPATH=src .venv/bin/python -m laplace_oracle.demo --arm "Oracle Aquila"`.',
        "",
        "Standalone inference parity remains unverified. Intended use is private synthetic forecasting research.",
    ]
    tmp = output.with_suffix(".partial")
    with tmp.open("wb") as handle:
        os.chmod(tmp, 0o600)
        with ZipFile(handle, "w", ZIP_DEFLATED, compresslevel=3) as z:
            z.writestr("README.md", "\n".join(card) + "\n")
            z.writestr("models.json", json.dumps(catalog, indent=2) + "\n")
            for name, (path, _) in files.items():
                z.write(path, name)
    with ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files) + 2:
            raise IOError("model-family archive readback failed")
        for name, (_, expected) in files.items():
            if sha256(z.read(name)).hexdigest() != expected:
                raise IOError(f"model-family checksum mismatch for {name}")
    os.replace(tmp, output)
    result = dict(
        bytes=output.stat().st_size,
        sha256=file_digest(output).hex(),
        models=[m["name"] for m in catalog],
    )
    save(receipt, result)
    return result


if __name__ == "__main__":
    print(build())
