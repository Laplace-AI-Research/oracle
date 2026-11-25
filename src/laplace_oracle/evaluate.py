"""Freeze model identities and sample size before opening either test panel."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import variance

from .archive import inventory
from .baselines import symbolic
from .benchmark import BUDGETS
from .hosted import service
from .learning import MODEL, Renderer
from .panels import HOME, load_panel, save
from .rollout import Task, panel
from .sft import SEEDS


def load(path: Path):
    return json.loads(path.read_bytes())


def freeze() -> dict:
    target = HOME / "evaluation-freeze.json"
    if target.exists():
        return load(target)
    cases = load_panel("dev")
    tasks = [Task(c, BUDGETS[i % 4]) for i, c in enumerate(cases)]
    renderer = Renderer()
    arms = {"base": MODEL}
    retained = {m["hosted"]["sampler"]: m for m in inventory()}
    if len(retained) != 2 * len(SEEDS):
        raise ValueError("evaluation requires all six verified private adapters")
    diffs = []
    with service("evaluation-design") as svc:
        for seed in SEEDS:
            sft = load(HOME / "selection" / str(seed) / "selected.json")
            rl = load(HOME / "models" / f"rl-{seed}" / "final.json")
            if (
                rl["parent"] != sft["sampler"]
                or rl["updates"] != 32
                or any(
                    item["seed"] != seed or item != retained[item["sampler"]]["hosted"]
                    for item in (sft, rl)
                )
            ):
                raise ValueError(
                    "selected checkpoint, RL lineage or local export mismatch"
                )
            a = svc.create_sampling_client(model_path=sft["sampler"]).result()
            b = svc.create_sampling_client(model_path=rl["sampler"]).result()
            s = panel(
                a,
                renderer,
                sft["name"],
                tasks,
                HOME / "selection" / str(seed) / "episodes",
                0,
            )
            r = panel(
                b,
                renderer,
                rl["name"],
                tasks,
                HOME / "evaluation-design" / "episodes",
                0,
            )
            arms[f"sft-{seed}"] = sft["sampler"]
            arms[f"rl-{seed}"] = rl["sampler"]
            diffs.extend(y["reward"] - x["reward"] for x, y in zip(s, r, strict=True))
    estimate = variance(diffs)
    n = max(64, ceil(1.96**2 * estimate / 0.01**2))
    manifest = load(HOME / "manifest.json")
    sources = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    design = dict(
        arms=arms,
        adapter_sha256={
            k: retained[path]["files"]["adapter_model.safetensors"]["sha256"]
            for k, path in arms.items()
            if k != "base"
        },
        budgets=BUDGETS,
        seeds=SEEDS,
        temperature=0,
        counts={
            split: {
                f: min(count, n)
                for f, count in manifest["splits"][split]["families"].items()
            }
            for split in ("iid", "ood")
        },
        dev_paired_variance_proxy=estimate,
        uncapped_family_target=n,
        protocol_sha256=sha256((HOME / "design.json").read_bytes()).hexdigest(),
        manifest_sha256=sha256((HOME / "manifest.json").read_bytes()).hexdigest(),
        sources=sources,
        rule="first N per family in precommitted manifest order",
    )
    save(target, design)
    return design


def evaluate() -> None:
    frozen = freeze()
    if (
        sha256((HOME / "manifest.json").read_bytes()).hexdigest()
        != frozen["manifest_sha256"]
    ):
        raise ValueError("sealed manifest changed")
    if (
        sha256((HOME / "design.json").read_bytes()).hexdigest()
        != frozen["protocol_sha256"]
    ):
        raise ValueError("frozen design changed")
    for name in (
        "benchmark.py",
        "environment.py",
        "rollout.py",
        "learning.py",
        "protocol.py",
        "reference.py",
        "scoring.py",
        "hosted.py",
        "evaluate.py",
    ):
        if (
            sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            != frozen["sources"][name]
        ):
            raise ValueError(f"frozen evaluator changed: {name}")
    r = Renderer()
    folder = HOME / "evaluation"
    with service("frozen-evaluation") as svc:
        for split in ("iid", "ood"):
            used = Counter()
            tasks = []
            for case in load_panel(split, evaluation=True):
                if used[case.family] < frozen["counts"][split][case.family]:
                    used[case.family] += 1
                    tasks.extend(Task(case, b) for b in BUDGETS)
            if dict(used) != frozen["counts"][split]:
                raise ValueError("panel size differs from freeze")

            def run_arm(item):
                arm, path = item
                output = folder / split / f"{arm}.json"
                if output.exists():
                    return
                client = (
                    svc.create_sampling_client(base_model=MODEL)
                    if arm == "base"
                    else svc.create_sampling_client(model_path=path)
                ).result()
                rows = panel(client, r, arm, tasks, folder / split / "episodes", 0)
                save(output, rows)
                print(split, arm, "completed episodes", len(rows), flush=True)

            # Each arm owns disjoint episode IDs and checkpoint-specific receipts.
            with ThreadPoolExecutor(max_workers=2) as executor:
                list(executor.map(run_arm, frozen["arms"].items()))
            for baseline in (
                "prior",
                "random",
                "fixed",
                "greedy",
                "exact",
                "all_evidence",
            ):
                dest = folder / split / f"control-{baseline}.json"
                if not dest.exists():
                    save(dest, [symbolic(t.case, t.budget, baseline) for t in tasks])


if __name__ == "__main__":
    evaluate()
