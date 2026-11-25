"""Fixed public histories for belief-only and duplicate-purchase diagnostics."""

import json
from pathlib import Path

from .benchmark import BUDGETS
from .environment import Episode, Limits
from .hosted import sample_one, service
from .learning import MODEL, Renderer
from .panels import HOME, load_panel, save
from .protocol import InvalidAction, Query, parse
from .rollout import Task, panel
from .scoring import Weights
from .world import Law, World, posterior


def fixtures(sampler, renderer: Renderer, arm: str, folder: Path) -> list[dict]:
    rows = []
    for independent, a, b in [(False, 1, 1), (False, 0, 0), (True, 1, 1), (True, 1, 0)]:
        law = Law(independent=independent)
        # Fixed values are grader-only. Prefixes are identical across checkpoints.
        ep = Episode(World(1, a, b), law, Limits(), Weights())
        for depth in range(3):
            label = f"{'independent' if independent else 'copy'}-{a}{b}-{depth}"
            path = folder / arm / f"{label}.json"
            prompt = renderer.prompt(ep.view)
            if not path.exists():
                sample = sample_one(sampler, renderer, prompt, 128, 0, 173)
                save(path, sample)
            sample = json.loads(path.read_bytes())
            if sample["prompt"] != prompt:
                raise ValueError("diagnostic prompt mismatch")
            receipt = renderer.receipt(prompt, sample["ids"], sample["reason"])
            try:
                if receipt.truncated:
                    raise InvalidAction("truncated")
                action = parse(receipt.final)
                p = action.p / 1000
                source = action.source if isinstance(action, Query) else None
                valid = source is None or source in [s.id for s in ep.view.sources]
            except InvalidAction:
                p, source, valid = None, None, False
            q = posterior(law, {h.source: h.reading for h in ep.view.history})
            rows.append(
                dict(
                    arm=arm,
                    fixture=label,
                    truth=float(q),
                    p=p,
                    query=source,
                    valid=valid,
                    tokens=len(receipt.output_ids),
                )
            )
            if depth < 2:
                query = json.dumps(
                    {"action": "query", "source": "AB"[depth], "p": f"{float(q):.3f}"},
                    separators=(",", ":"),
                )
                ep.step(depth, renderer.receipt(prompt, renderer.target(query), "stop"))
    save(folder / f"{arm}-summary.json", rows)
    return rows


def base_development() -> None:
    folder = HOME / "diagnostics"
    r = Renderer()
    with service("base-development") as svc:
        client = svc.create_sampling_client(base_model=MODEL).result()
        fixtures(client, r, "base", folder)
        tasks = [Task(c, BUDGETS[i % 4]) for i, c in enumerate(load_panel("dev"))]
        rows = panel(client, r, "base", tasks, folder / "base-dev-episodes", 0)
        save(folder / "base-dev.json", rows)
        print(
            "Base development",
            len(rows),
            "valid",
            sum(row["p"] is not None for row in rows),
        )


if __name__ == "__main__":
    base_development()
