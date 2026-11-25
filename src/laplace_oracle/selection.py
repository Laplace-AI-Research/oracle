"""Select a checkpoint on the prespecified development panel."""

import json
from statistics import mean

from .benchmark import BUDGETS
from .hosted import service
from .learning import Renderer
from .panels import HOME, load_panel, save
from .rollout import Task, panel
from .sft import arm_name


def score_checkpoint(
    svc, renderer, checkpoint: dict, tasks: list[Task], folder
) -> dict:
    name = checkpoint["name"]
    summary = folder / f"{name}.json"
    if summary.exists():
        return json.loads(summary.read_bytes())
    sampler = svc.create_sampling_client(model_path=checkpoint["sampler"]).result()
    rows = panel(sampler, renderer, name, tasks, folder / "episodes", 0)
    item = dict(
        **checkpoint,
        n=len(rows),
        valid=mean(x["reason"] == "stop" for x in rows),
        reward=mean(x["reward"] for x in rows),
        mean_tokens=mean(x["tokens"] for x in rows),
    )
    save(summary, item)
    print(name, "dev validity", item["valid"], "utility", item["reward"], flush=True)
    return item


def development(seed: int, rates: tuple[float, ...]) -> dict:
    folder = HOME / "selection" / str(seed)
    result = folder / "selected.json"
    if result.exists():
        return json.loads(result.read_bytes())
    cases = load_panel("dev")
    tasks = [Task(case, BUDGETS[i % 4]) for i, case in enumerate(cases)]
    r = Renderer()
    scores = []
    with service(f"development-{seed}") as svc:
        for lr in rates:
            arm = arm_name(seed, lr)
            for quarter in range(1, 5):
                checkpoint = json.loads(
                    (HOME / "models" / arm / f"quarter-{quarter}.json").read_bytes()
                )
                scores.append(score_checkpoint(svc, r, checkpoint, tasks, folder))
    eligible = [x for x in scores if x["valid"] >= 0.99]
    if not eligible:
        raise RuntimeError("no eligible SFT checkpoint on development")
    best = min(
        eligible, key=lambda x: (-x["reward"], x["mean_tokens"], x["quarter"], x["lr"])
    )
    save(result, best)
    return best
