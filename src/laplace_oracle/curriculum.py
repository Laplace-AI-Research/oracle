"""Secondary development-only schedule comparison, matched at the fixed full epoch."""

from collections import Counter

from .benchmark import BUDGETS, digest
from .hosted import service
from .learning import Renderer
from .panels import HOME, load_panel, save
from .rollout import Task
from .selection import score_checkpoint
from .sft import BATCH, SEED, examples, order_examples, train


def run() -> None:
    folder = HOME / "secondary" / "curriculum"
    rows = examples()
    ordered = order_examples(rows, SEED, True)
    manifest = lambda seq: sorted(
        digest([r["uid"], r["prompt"], r["target"]]) for r in seq
    )
    if manifest(ordered) != manifest(rows):
        raise ValueError("curriculum changed sample multiset")
    counts = [
        dict(
            Counter(
                r["family"]
                for r in ordered[len(rows) * q // 4 : len(rows) * (q + 1) // 4]
            )
        )
        for q in range(4)
    ]
    save(
        folder / "design.json",
        dict(
            seed=SEED,
            lr=0.0001,
            batch=BATCH,
            epochs=1,
            selection="fixed last quarter",
            comparison="shuffled q4 versus staged q4, identical train rows",
            dataset_multiset=digest(manifest(rows)),
            quarter_family_counts=counts,
            scope="secondary dev only",
            max_additional_sft_runs=1,
        ),
    )
    candidate = train(SEED, 0.0001, staged=True)[-1]
    tasks = [Task(c, BUDGETS[i % 4]) for i, c in enumerate(load_panel("dev"))]
    with service("curriculum-development") as svc:
        result = score_checkpoint(svc, Renderer(), candidate, tasks, folder)
    print("Staged full epoch dev utility", result["reward"], flush=True)


if __name__ == "__main__":
    run()
