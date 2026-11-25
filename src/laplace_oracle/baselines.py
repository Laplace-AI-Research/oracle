"""Run paired symbolic controls on verified development instances."""

import json
from collections import defaultdict

from .benchmark import BUDGETS, network, stream
from .environment import Episode, Limits
from .panels import HOME, Case, load_panel, save
from .reference import Reference, wire
from .sampler import Receipt
from .scoring import Weights


def symbolic(case: Case, budget: int, name: str) -> dict:
    law = network(case.family, case.root)
    world = law.draw(case.root)
    ref = Reference(law)
    rng = stream(case.root, f"control/{name}/{budget}")
    episode = Episode(world, law, Limits(credits=budget), Weights(token=0))
    while episode.terminal is None:
        if name == "all_evidence":
            mass, positive = ref.masses(tuple(sorted(world.readings)))
            action = wire(positive / mass, None)
        else:
            action = ref.action(episode.view, name, rng)
        # A symbolic decision generates no model tokens.
        episode.step(len(episode.steps), Receipt(action.encode(), (), 0, False))
    score = episode.terminal
    return dict(
        uid=case.uid,
        family=case.family,
        budget=budget,
        arm=name,
        y=world.y,
        p=score.p_thousandths,
        brier=float(score.brier),
        reward=float(score.reward),
        spend=score.credits_spent,
        purchases=len(episode.view.history),
    )


def run() -> None:
    cases = load_panel("dev")
    rows = [
        symbolic(case, b, policy)
        for case in cases
        for b in BUDGETS
        for policy in ("exact", "greedy", "fixed", "random", "prior", "all_evidence")
    ]
    save(HOME / "development" / "baselines.json", rows)
    bins = defaultdict(list)
    for r in rows:
        bins[r["arm"]].append(r["reward"])
    print(json.dumps({k: round(sum(v) / len(v), 6) for k, v in bins.items()}))


if __name__ == "__main__":
    run()
