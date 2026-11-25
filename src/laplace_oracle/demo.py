"""Play a fresh public copy-sensor fixture with a verified hosted checkpoint."""

import argparse
import json
from dataclasses import asdict

from .environment import Episode, Limits
from .hosted import sample_one, service
from .learning import MODEL, Renderer
from .model_names import MODEL_NAMES
from .panels import HOME


def available():
    checkpoints = {
        receipt.parent.name: receipt
        for location in ("candidates", "delivery")
        for receipt in (HOME / location).glob("*/verified.json")
    }
    freeze = HOME / "evaluation-freeze.json"
    if freeze.is_file():
        frozen = json.loads(freeze.read_bytes())
        by_sampler = {
            json.loads(p.read_bytes())["model"]["sampler"]: p
            for p in checkpoints.values()
        }
        for arm, name in MODEL_NAMES.items():
            path = frozen["arms"][arm]
            if path in by_sampler:
                checkpoints[name] = by_sampler[path]
    return checkpoints


def play_demo(arm: str, seed: int, credits: int) -> tuple[dict, dict]:
    r = Renderer()
    if arm == "base":
        path = MODEL
    else:
        item = json.loads(available()[arm].read_bytes())
        path = item["model"]["sampler"]
    episode = Episode.reset(seed, limits=Limits(credits=credits))
    public = {"reset": asdict(episode.view), "turns": []}
    with service("private-demo") as svc:
        sampler = (
            svc.create_sampling_client(base_model=MODEL)
            if arm == "base"
            else svc.create_sampling_client(model_path=path)
        ).result()
        while episode.terminal is None:
            prompt = r.prompt(episode.view)
            sampled = sample_one(
                sampler, r, prompt, episode.max_tokens, 0, 173 + len(episode.steps)
            )
            receipt = r.receipt(prompt, sampled["ids"], sampled["reason"])
            result = episode.step(len(episode.steps), receipt)
            turn = {"final": receipt.final.decode("utf-8", errors="replace")}
            if not result.done:
                turn["observation"] = asdict(result.view)
            public["turns"].append(turn)
    return public, dict(arm=arm, seed=seed, model=path, **asdict(episode.terminal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        required=True,
        help="base or a verified private adapter name",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--credits", type=int, choices=(0, 2, 4, 8), default=4)
    parser.add_argument("--scoring", action="store_true")
    args = parser.parse_args()
    allowed = {"base", *available()}
    if args.arm not in allowed:
        parser.error("available models: " + ", ".join(sorted(allowed)))
    public, private = play_demo(args.arm, args.seed, args.credits)
    print(json.dumps(private if args.scoring else public, indent=2, default=float))


if __name__ == "__main__":
    main()
