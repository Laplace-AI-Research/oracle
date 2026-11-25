"""Run the private training study after verified qualification and design freeze."""

import json

import tinker

from .hosted import backup, service
from .learning import MODEL
from .panels import HOME, save
from .reinforcement import learn
from .selection import development
from .sft import RATES, SEEDS, train


def preserve(item: dict) -> None:
    folder = HOME / "delivery" / item["name"]
    if (folder / "verified.json").exists():
        return
    with service("export-" + item["name"]) as svc:
        client = svc.create_training_client_from_state_with_optimizer(
            item["state"], base_model=MODEL
        ).result()
        files = backup(tinker.RestClient(), client, item["name"], folder)
        save(folder / "verified.json", dict(model=item, files=files))


def main() -> None:
    q = json.loads((HOME / "qualification" / "complete.json").read_bytes())
    if not q["valid"] or not q["backup_bytes"]:
        raise RuntimeError("qualification incomplete")
    if not (HOME / "design.json").is_file():
        raise RuntimeError("missing frozen design")
    primary_lr = None
    for seed in SEEDS:
        rates = RATES if primary_lr is None else (primary_lr,)
        for lr in rates:
            train(seed, lr)
        selected = development(seed, rates)
        primary_lr = selected["lr"]
        preserve(selected)
        result = learn(selected)
        preserve(result)
    print("Model family trained and exported.", flush=True)


if __name__ == "__main__":
    main()
