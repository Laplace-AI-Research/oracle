"""Teacher-forced likelihood change on fixed public dev contexts across RL updates."""

import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

import tinker

from .benchmark import BUDGETS, digest
from .hosted import service
from .learning import SEEDS
from .panels import HOME, load_panel, save


def run(seed: int) -> dict:
    folder = HOME / "diagnostics" / "drift" / str(seed)
    selected = json.loads(
        (HOME / "selection" / str(seed) / "selected.json").read_bytes()
    )
    examples = []
    for i, case in enumerate(load_panel("dev")[:12]):
        key = digest([selected["name"], case.uid, BUDGETS[i % 4], 0, 0, 173])
        path = HOME / "selection" / str(seed) / "episodes" / key / "step-0.json"
        segment = json.loads(path.read_bytes())
        examples.append((case.uid, segment["prompt"], segment["ids"]))
    paths = {"sft": selected["sampler"]}
    for j in (8, 16, 24, 32):
        path = HOME / "models" / f"rl-{seed}" / f"completed-{j:02}.json"
        paths[str(j)] = json.loads(path.read_bytes())["sampler"]
    with service(f"fixed-context-drift-{seed}") as svc:
        for label, path in paths.items():
            dest = folder / f"{label}.json"
            if dest.exists():
                continue
            client = svc.create_sampling_client(model_path=path).result()

            def score(example, sampler=client):
                uid, prompt, generated = example
                context = tinker.types.ModelInput.from_ints(prompt + generated)
                lps = sampler.compute_logprobs(
                    context, prompt_logprobs_last_n=len(generated)
                ).result()
                return dict(uid=uid, logprobs=lps[-len(generated) :])

            with ThreadPoolExecutor(max_workers=6) as pool:
                records = list(pool.map(score, examples))
            save(dest, records)
    before = json.loads((folder / "sft.json").read_bytes())
    summary = {}
    for update in paths:
        after = json.loads((folder / f"{update}.json").read_bytes())
        values = []
        for a, b in zip(before, after, strict=True):
            if a["uid"] != b["uid"]:
                raise ValueError("fixed-context pairing mismatch")
            values.extend(
                y - x for x, y in zip(a["logprobs"], b["logprobs"], strict=True)
            )
        summary[update] = dict(
            contexts=len(before),
            tokens=len(values),
            mean_logprob_change=mean(values),
            mean_absolute_change=mean(map(abs, values)),
        )
    save(folder / "summary.json", summary)
    return summary


if __name__ == "__main__":
    for seed in SEEDS:
        result = run(seed)
        print(seed, result["32"], flush=True)
