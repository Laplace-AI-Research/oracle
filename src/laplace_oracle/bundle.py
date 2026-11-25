"""Package the verified private study for the owner after independent replay."""

import json
import os
from zipfile import ZIP_DEFLATED, ZipFile

from .archive import inventory
from .hosted import file_digest
from .panels import HOME, save

SUFFIXES = {".json", ".jsonl", ".txt", ".md", ".png", ".safetensors", ".jinja", ".zip"}


def bundle():
    out = HOME.parent / "laplace-oracle-private-v1.zip"
    manifest = HOME.parent / "laplace-oracle-private-v1.sha256.json"
    if manifest.exists():
        data = json.loads(manifest.read_bytes())
        if file_digest(out).hex() != data["sha256"]:
            raise ValueError("private bundle checksum mismatch")
        return data
    for path in (
        "report/research-report.md",
        "report/model-card.md",
        "report/dataset-card.md",
        "report/scorecard.json",
        "archive/verified-iid.json",
        "archive/verified-ood.json",
    ):
        if not (HOME / path).is_file():
            raise ValueError(f"required result missing: {path}")
    models = inventory()
    if len(models) != 6:
        raise ValueError("expected six verified delivery checkpoints")
    files = sorted(
        p
        for p in HOME.rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and p.suffix in SUFFIXES
        and not p.name.startswith(".")
    )
    tmp = out.with_suffix(".partial")
    with tmp.open("wb") as handle:
        os.chmod(tmp, 0o600)
        with ZipFile(handle, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for p in files:
                z.write(p, p.relative_to(HOME))
    with ZipFile(tmp) as z:
        bad = z.testzip()
        if bad is not None or len(z.namelist()) != len(files):
            raise IOError("private bundle failed readback")
    data = dict(
        sha256=file_digest(tmp).hex(),
        bytes=tmp.stat().st_size,
        files=len(files),
        models=[m["name"] for m in models],
        contents="private, includes sealed seeds and weights",
    )
    os.replace(tmp, out)
    save(manifest, data)
    return data


if __name__ == "__main__":
    print(bundle())
