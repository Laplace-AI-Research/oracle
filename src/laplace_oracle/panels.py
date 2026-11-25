"""Generate private, content-addressed study panels before training."""

import argparse
import json
import os
import secrets
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from .benchmark import OOD_FAMILIES, TRAIN_FAMILIES, VERSION, compact, digest, network

HOME = Path(__file__).resolve().parents[2] / "artifacts" / "experiment-v1"
COUNTS = {"train": 2000, "rl": 512, "dev": 256, "iid": 384, "ood": 512}
HELD_OUT = ("iid", "ood")


def write_once(path: Path, content: bytes) -> None:
    """Publish a complete immutable file, allowing identical retries."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name("." + path.name + "." + secrets.token_hex(8))
    try:
        with tmp.open("xb") as f:
            os.chmod(tmp, 0o600)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"immutable artifact differs: {path.name}")
    finally:
        tmp.unlink(missing_ok=True)


def save(path: Path, data: object) -> None:
    write_once(path, (compact(data) + "\n").encode())


@dataclass(frozen=True)
class Case:
    family: str
    root: str
    uid: str


def build(home: Path = HOME, counts: dict[str, int] = COUNTS) -> dict:
    roots_file = home / "private" / "roots.json"
    if not roots_file.exists():
        save(roots_file, {name: secrets.token_hex(32) for name in counts})
    roots = json.loads(roots_file.read_bytes())
    if len(set(roots.values())) != len(counts):
        raise ValueError("seed-bank collision")
    seen_uid: set[str] = set()
    seen_params: set[str] = set()
    topologies: dict[str, set[str]] = {}
    report = {"version": VERSION, "splits": {}}
    for split, count in counts.items():
        families = OOD_FAMILIES if split == "ood" else TRAIN_FAMILIES
        rows = []
        excluded = 0
        family_counts: Counter = Counter()
        topology = set()
        mechanism = set()
        for i in range(count):
            family = families[i % len(families)]
            attempt = 0
            while True:
                root = digest([roots[split], i, attempt])
                law = network(family, root)
                params = law.signature("parameters")
                if params not in seen_params:
                    break
                attempt += 1
                excluded += 1
            uid = digest([VERSION, root])
            if uid in seen_uid:
                raise ValueError("instance ID collision")
            seen_uid.add(uid)
            seen_params.add(params)
            topology.add(law.signature("topology"))
            mechanism.add(law.signature("mechanism"))
            family_counts[family] += 1
            rows.append(compact(asdict(Case(family, root, uid))))
        topologies[split] = topology
        encoded = ("\n".join(rows) + "\n").encode()
        folder = "sealed" if split in HELD_OUT else "development"
        write_once(home / folder / f"{split}.jsonl", encoded)
        report["splits"][split] = dict(
            n=count,
            families=dict(family_counts),
            sha256=sha256(encoded).hexdigest(),
            topology=sorted(topology),
            mechanisms=sorted(mechanism),
            duplicate_parameters_resampled=excluded,
        )
    if any(topologies["ood"] & topologies[s] for s in counts if s != "ood"):
        raise ValueError("structural OOD overlap")
    report["distinct_instances"] = len(seen_uid)
    report["distinct_parameterized_laws"] = len(seen_params)
    save(home / "manifest.json", report)
    return report


def load_panel(
    split: str, home: Path = HOME, *, evaluation: bool = False
) -> list[Case]:
    if split not in COUNTS or (split in HELD_OUT and not evaluation):
        raise ValueError("split unavailable in this mode")
    if split in HELD_OUT:
        freeze = home / "evaluation-freeze.json"
        if not freeze.exists():
            raise ValueError("missing frozen evaluation protocol")
        expected = json.loads(freeze.read_bytes()).get("manifest_sha256")
        if expected != sha256((home / "manifest.json").read_bytes()).hexdigest():
            raise ValueError("sealed evaluation freeze does not bind this manifest")
    folder = "sealed" if split in HELD_OUT else "development"
    manifest = json.loads((home / "manifest.json").read_bytes())
    content = (home / folder / f"{split}.jsonl").read_bytes()
    if sha256(content).hexdigest() != manifest["splits"][split]["sha256"]:
        raise ValueError("panel digest mismatch")
    return [Case(**row) for row in map(json.loads, content.splitlines())]


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = build()
    print(
        "Verified disjoint instances and parameterized laws:",
        result["distinct_instances"],
    )
    print("Structural OOD topology overlap: 0")
