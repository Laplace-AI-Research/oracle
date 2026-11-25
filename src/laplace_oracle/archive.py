"""Make a checksummed private source snapshot and verify trained adapter inventories."""

import io
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .hosted import file_digest
from .panels import HOME, save, write_once

REPO = Path(__file__).resolve().parents[2]


def source_snapshot() -> dict:
    files = [
        REPO / x
        for x in ("AGENTS.md", "README.md", "pyproject.toml", "study-requirements.txt")
    ]
    for pattern in (
        "docs/*.md",
        "src/laplace_oracle/*.py",
        "scripts/*.sh",
        "tests/*.py",
        "examples/*.json",
    ):
        files.extend(REPO.glob(pattern))
    buf = io.BytesIO()
    hashes = {}
    with ZipFile(buf, "w") as z:
        for path in sorted(files):
            name = str(path.relative_to(REPO))
            content = path.read_bytes()
            hashes[name] = sha256(content).hexdigest()
            meta = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            meta.compress_type = ZIP_DEFLATED
            meta.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            z.writestr(meta, content)
    raw = buf.getvalue()
    fingerprint = sha256(raw).hexdigest()
    target = HOME / "archive" / f"source-{fingerprint}.zip"
    write_once(target, raw)
    return {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "zip": str(target.relative_to(HOME)),
        "sha256": fingerprint,
        "files": hashes,
    }


def inventory() -> list[dict]:
    items = []
    for receipt in sorted((HOME / "delivery").glob("*/verified.json")):
        data = json.loads(receipt.read_bytes())
        name = data["model"]["name"]
        root = receipt.parent / "export" / name
        for file, info in data["files"].items():
            path = root / file
            if (
                path.stat().st_size != info["bytes"]
                or file_digest(path).hex() != info["sha256"]
            ):
                raise ValueError("delivered weight checksum or length mismatch")
        items.append(
            dict(
                name=name,
                hosted=data["model"],
                local=str(root.relative_to(HOME)),
                files=data["files"],
            )
        )
    return items


if __name__ == "__main__":
    snapshot = source_snapshot()
    save(HOME / "archive" / f"manifest-{snapshot['sha256']}.json", snapshot)
    print("Verified private source snapshot", snapshot["sha256"])
