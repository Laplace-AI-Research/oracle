"""Rebuild interrupted RL updates from the original acknowledged behavior logs."""

import argparse
import json
import secrets

from .hosted import checkpoint, service, storage, update
from .learning import MODEL
from .panels import HOME, load_panel, save
from .reinforcement import gradient_batch


def read(path):
    return json.loads(path.read_bytes())


def pending_block(folder, begin: int) -> str | None:
    """Select the unique acknowledged suffix before allowing fresh sampling."""
    candidates = []
    for intent in (folder / "attempts").glob(f"*/intent-{begin}.json"):
        decision = (
            folder / "recoveries" / f"superseded-{begin}-{intent.parent.name}.json"
        )
        if decision.exists():
            recorded = read(decision)
            if (recorded["attempt"], recorded["begin"], recorded["reason"]) != (
                intent.parent.name,
                begin,
                "divergent replay before optimizer step",
            ):
                raise ValueError("invalid RL recovery decision")
            continue
        candidates.append(intent)
    if not candidates:
        return None
    if len(candidates) != 1:
        raise RuntimeError(
            "multiple attempts at this update; resolve lineage before resuming"
        )
    source = candidates[0].parent
    if not all(
        (source / f"updated-{i}.json").is_file() for i in range(begin, begin + 8)
    ):
        raise RuntimeError(
            "partial or ambiguous update block; preserve original receipts"
        )
    return source.name


def recover(
    seed: int, original: str, *, execute: bool = False, begin: int | None = None
) -> dict:
    root = HOME / "models" / f"rl-{seed}"
    selection = read(HOME / "selection" / str(seed) / "selected.json")
    checkpoints = sorted(root.glob("completed-*.json"))
    latest = read(checkpoints[-1])["updates"] if checkpoints else 0
    if begin is None:
        begin = latest
    if begin not in (0, 8, 16, 24) or begin > latest or (execute and begin != latest):
        raise ValueError(
            "recovery requires an available parent; execution requires the latest durable state"
        )
    parent = read(root / f"completed-{begin:02}.json") if begin else selection
    source = root / "attempts" / original
    data = load_panel("rl")

    def batch(index):
        history = read(source / f"intent-{index}.json")
        result = read(source / f"updated-{index}.json")
        keys = history["episodes"]
        name = f"rl-{seed}-{original}-update-{index}"
        if len(set(keys)) != 64 or len(keys) != 64 or history["snapshot"] != name:
            raise ValueError("invalid original snapshot or duplicate rollout")
        episodes = source / "episodes"
        rows = [read(episodes / key / "outcome.json") for key in keys]
        positions, zeros = gradient_batch(
            rows, data[index * 16 : index * 16 + 16], name, episodes
        )
        active = sum(sum(w != 0 for w in p.weights) for p in positions)
        m = result["metrics"]
        if (
            active != m.get("active_positions", 0)
            or zeros != result["zero_groups"]
            or sum(len(p.inputs) for p in positions) != m.get("input_positions", 0)
            or sum(r["tokens"] for r in rows) != result["tokens"]
        ):
            raise ValueError("original batch accounting changed")
        return positions, m

    end = begin + 8
    if end > 32:
        raise ValueError("no pending eight-update recovery block")
    counts = [len(batch(i)[0]) for i in range(begin, end)]
    audit = dict(
        seed=seed,
        original=original,
        begin=begin,
        end=end,
        reconstructed_segments=counts,
        parent=parent["state"],
    )
    if not execute:
        return audit
    storage()
    log = root / "recoveries" / secrets.token_hex(6)
    save(log / "audit.json", audit)
    with service(f"recover-rl-{seed}") as svc:
        restore = (
            svc.create_training_client_from_state_with_optimizer
            if begin
            else svc.create_training_client_from_state
        )
        client = restore(parent["state"], base_model=MODEL).result()
        for index in range(begin, end):
            positions, old = batch(index)
            metrics = (
                update(
                    client,
                    positions,
                    3e-5,
                    "importance_sampling",
                    replay_reference=old["reduction"],
                )
                if positions
                else {}
            )
            save(log / f"replayed-{index}.json", metrics)
        name = f"rl-{seed}-u{end}"
        paths = checkpoint(client, name, log)
        item = dict(
            **paths,
            updates=end,
            seed=seed,
            attempt=original,
            name=name,
            parent=selection["sampler"],
            recovery=str(log.relative_to(root)),
        )
        save(root / f"completed-{end:02}.json", item)
        if end == 32:
            save(root / "final.json", item)
        return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("attempt")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--begin", type=int, choices=(0, 8, 16, 24))
    args = parser.parse_args()
    print(recover(args.seed, args.attempt, execute=args.execute, begin=args.begin))
