"""Compare beliefs after exactly the same public acquisition on held-out worlds."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from .benchmark import digest, network
from .environment import Episode, Limits
from .hosted import sample_one, service
from .learning import MODEL, Renderer
from .panels import HOME, Case, load_panel, save
from .protocol import InvalidAction, Query, parse
from .reference import Reference, wire
from .sampler import Receipt
from .scoring import Weights

PER_FAMILY = 16
BUDGET = 4


def fixed_history(case: Case):
    law = network(case.family, case.root)
    ep = Episode(law.draw(case.root), law, Limits(credits=BUDGET), Weights())
    oracle = Reference(law)
    if ep.view.sources:
        source = min(ep.view.sources, key=lambda s: (s.price, s.id))
        before = oracle.at(ep.view).posterior
        # This public prefix reports the prior before the reference policy buys anything.
        ep.step(0, Receipt(wire(before, source.id).encode(), (), 0, False))
    return ep.view, float(oracle.at(ep.view).posterior)


def probe(client, renderer, arm: str, case: Case, folder: Path):
    view, q = fixed_history(case)
    prompt = renderer.prompt(view)
    target = folder / arm / case.uid
    step, dispatch = target / "step-0.json", target / "dispatch-0.json"
    if not step.exists():
        if dispatch.exists():
            raise RuntimeError("ambiguous matched-history sampling request")
        save(dispatch, dict(arm=arm, prompt_hash=digest(prompt)))
        save(step, sample_one(client, renderer, prompt, 128, 0, 173))
    record = json.loads(step.read_bytes())
    if record["prompt"] != prompt:
        raise ValueError("matched history has a different public prompt")
    response = renderer.receipt(prompt, record["ids"], record["reason"])
    try:
        act = parse(response.final)
        if (
            response.truncated
            or isinstance(act, Query)
            and act.source not in {s.id for s in view.sources}
        ):
            raise InvalidAction("illegal or truncated action")
        p = act.p / 1000
    except InvalidAction:
        p = None
    return dict(
        uid=case.uid,
        family=case.family,
        prompt_hash=digest(prompt),
        p=p,
        q=q,
        depth=len(view.history),
        squared_error=(p - q) ** 2 if p is not None else None,
        tokens=len(record["ids"]),
    )


def run():
    frozen = json.loads((HOME / "evaluation-freeze.json").read_bytes())
    root = HOME / "diagnostics" / "matched-holdout"
    r = Renderer()
    result = {}
    with service("matched-heldout-beliefs") as svc:
        for split in ("iid", "ood"):
            counts = Counter()
            cases = []
            for case in load_panel(split, evaluation=True):
                if counts[case.family] < min(
                    PER_FAMILY, frozen["counts"][split][case.family]
                ):
                    cases.append(case)
                    counts[case.family] += 1
            reference = None
            result[split] = {}
            for arm, path in frozen["arms"].items():
                out = root / split / (arm + ".json")
                if not out.exists():
                    c = (
                        svc.create_sampling_client(base_model=MODEL)
                        if arm == "base"
                        else svc.create_sampling_client(model_path=path)
                    ).result()
                    with ThreadPoolExecutor(max_workers=12) as pool:
                        rows = list(
                            pool.map(
                                lambda x: probe(
                                    c, r, arm, x, root / split / "episodes"
                                ),
                                cases,
                            )
                        )
                    save(out, rows)
                rows = json.loads(out.read_bytes())
                if [x["uid"] for x in rows] != [case.uid for case in cases]:
                    raise ValueError("unpaired matched-history panel")
                layout = [(x["prompt_hash"], x["q"]) for x in rows]
                if reference is not None and layout != reference:
                    raise ValueError("arms saw unequal fixed histories")
                reference = layout
                errors = [x["squared_error"] for x in rows if x["p"] is not None]
                result[split][arm] = dict(
                    n=len(rows),
                    valid=len(errors),
                    valid_posterior_mse=mean(errors) if errors else None,
                    all_attempt_error=(sum(errors) + len(rows) - len(errors))
                    / len(rows),
                )
    save(root / "summary.json", result)
    return result


if __name__ == "__main__":
    print(run())
