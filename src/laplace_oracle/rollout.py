"""Private replayable model rollouts. Only the public view enters the renderer."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .benchmark import digest, network, stream
from .environment import Episode, Limits
from .hosted import sample_one
from .learning import Renderer
from .panels import Case, save
from .reference import Reference
from .scoring import Weights


@dataclass(frozen=True)
class Task:
    case: Case
    budget: int
    draw: int = 0


def play(
    client,
    renderer: Renderer,
    arm: str,
    task: Task,
    folder: Path,
    *,
    temperature: float,
    sample_seed: int = 173,
) -> dict:
    case = task.case
    key = digest([arm, case.uid, task.budget, task.draw, temperature, sample_seed])
    dest = folder / key
    final = dest / "outcome.json"
    if final.exists():
        return json.loads(final.read_bytes())
    law = network(case.family, case.root)
    ep = Episode(law.draw(case.root), law, Limits(credits=task.budget), Weights())
    oracle = Reference(law)
    traces = []
    while ep.terminal is None:
        step = len(traces)
        view = ep.view
        prompt = renderer.prompt(view)
        seed = stream(
            case.root, f"decode/{sample_seed}/{task.budget}/{task.draw}/{step}"
        ).randrange(2**30)
        path = dest / f"step-{step}.json"
        dispatch = dest / f"dispatch-{step}.json"
        if path.exists():
            segment = json.loads(path.read_bytes())
        else:
            if dispatch.exists():
                raise RuntimeError(f"ambiguous sampling request {key}/{step}")
            save(dispatch, dict(arm=arm, seed=seed, prompt_hash=digest(prompt)))
            segment = sample_one(
                client, renderer, prompt, ep.max_tokens, temperature, seed
            )
            save(path, segment)
        if segment["prompt"] != prompt:
            raise ValueError("public context reconstruction failed")
        receipt = renderer.receipt(prompt, segment["ids"], segment["reason"])
        decision = oracle.at(view)
        result = ep.step(step, receipt)
        costs = dict(decision.buy_losses)
        actual = (
            result.view.history[-1].source
            if len(result.view.history) > len(view.history)
            else None
        )
        traces.append(
            dict(
                step=step,
                q=float(decision.posterior),
                selected=actual,
                prior_sources=len(view.sources),
                prompt_tokens=len(prompt),
                tokens=len(receipt.output_ids),
                seconds=segment["seconds"],
                early=float(decision.stop_loss - decision.best[0])
                if actual is None
                else None,
                late=float(max(0, min(costs.values()) - decision.stop_loss))
                if actual
                else None,
                choice=float(costs[actual] - min(costs.values())) if actual else None,
            )
        )
    s = ep.terminal
    row = dict(
        key=key,
        arm=arm,
        uid=case.uid,
        family=case.family,
        budget=task.budget,
        draw=task.draw,
        y=s.y,
        p=s.p_thousandths,
        brier=float(s.brier),
        reward=float(s.reward),
        reason=s.reason,
        spend=s.credits_spent,
        tokens=s.generated_tokens,
        purchases=len(ep.view.history),
        turns=traces,
    )
    save(final, row)
    return row


def panel(
    client,
    renderer: Renderer,
    arm: str,
    tasks: list[Task],
    folder: Path,
    temperature: float,
    *,
    workers: int = 16,
) -> list[dict]:
    def run(task: Task) -> dict:
        return play(client, renderer, arm, task, folder, temperature=temperature)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, tasks))
