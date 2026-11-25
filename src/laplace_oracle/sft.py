"""One deterministic SFT sweep arm. Recover only from acknowledged checkpoints."""

import argparse
import json
import secrets
from hashlib import sha256
from random import Random

from .hosted import SEED, checkpoint, service, storage, trainer, update
from .learning import MODEL, SEEDS, shifted
from .panels import HOME, load_panel, save

BATCH = 64
RATES = (0.0001, 0.0002)


def arm_name(seed: int, lr: float) -> str:
    return f"sft-{seed}-lr{round(lr * 1000000)}"


def examples():
    path = HOME / "development" / "teacher.jsonl"
    raw = path.read_bytes()
    info = json.loads((path.parent / "teacher-summary.json").read_bytes())
    if sha256(raw).hexdigest() != info["sha256"]:
        raise ValueError("teacher shard digest mismatch")
    members = {c.uid for c in load_panel("train")}
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(row["uid"] not in members for row in rows):
        raise ValueError("foreign training case")
    return rows


def order_examples(rows: list[dict], seed: int, staged: bool) -> list[dict]:
    """Identical examples in both schedules; reserve easy cases in later quarters."""
    rows = list(rows)
    Random(seed).shuffle(rows)
    if not staged:
        return rows
    easy = [r for r in rows if r["family"] == "independent"]
    harder = [
        r for family in ("shared", "common") for r in rows if r["family"] == family
    ]
    sizes = [len(rows) * (q + 1) // 4 - len(rows) * q // 4 for q in range(4)]
    later = [size // 4 for size in sizes[1:]]
    counts = [len(easy) - sum(later), *later]
    if not 0 <= counts[0] <= sizes[0] or len(easy) + len(harder) != len(rows):
        raise ValueError("unexpected curriculum composition")
    ordered = []
    for q, (n, k) in enumerate(zip(sizes, counts, strict=True)):
        block = easy[:k] + harder[: n - k]
        del easy[:k], harder[: n - k]
        Random(seed + q + 1).shuffle(block)
        ordered.extend(block)
    return ordered


def train(
    seed: int, lr: float, through: int = 4, *, staged: bool = False
) -> list[dict]:
    rows = order_examples(examples(), seed, staged)
    arm = arm_name(seed, lr) + ("-curriculum" if staged else "")
    folder = HOME / "models" / arm
    completed = []
    for quarter in range(1, through + 1):
        done = folder / f"quarter-{quarter}.json"
        if done.exists():
            completed.append(json.loads(done.read_bytes()))
        else:
            break
    if len(completed) == through:
        return completed
    storage()
    attempt = folder / "attempts" / secrets.token_hex(6)
    with service(arm) as svc:
        if completed:
            client = svc.create_training_client_from_state_with_optimizer(
                completed[-1]["state"], base_model=MODEL
            ).result()
        else:
            client = trainer(svc, seed)
        for quarter in range(len(completed) + 1, through + 1):
            start, end = len(rows) * (quarter - 1) // 4, len(rows) * quarter // 4
            for i in range(start, end, BATCH):
                batch = [
                    shifted(row["prompt"], row["target"])
                    for row in rows[i : min(i + BATCH, end)]
                ]
                save(
                    attempt / f"intent-{i}.json",
                    dict(index=i, quarter=quarter, batch=len(batch)),
                )
                metrics = update(client, batch, lr, "cross_entropy")
                save(attempt / f"updated-{i}.json", metrics)
                print(arm, "updated through turn", min(i + BATCH, end), flush=True)
            name = f"{arm}-q{quarter}"
            # Each recovery attempt has an independent receipt pair.
            paths = checkpoint(client, name, attempt)
            item = dict(
                **paths, name=name, seed=seed, lr=lr, quarter=quarter, cursor=end
            )
            save(folder / f"quarter-{quarter}.json", item)
            completed.append(item)
    return completed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEED)
    parser.add_argument("--lr", type=float, choices=RATES, required=True)
    args = parser.parse_args()
    train(args.seed, args.lr)
