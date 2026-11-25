"""Independently replay recorded model outputs without calling the provider."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .benchmark import BUDGETS, network
from .environment import Episode, Limits
from .learning import Renderer
from .panels import HOME, load_panel, save
from .reference import Reference
from .scoring import Weights


def verify_rows(rows: list[dict], cases: dict, episodes: Path, r: Renderer) -> dict:
    reasons = Counter()
    tokens = turns = 0
    rewards = []
    for row in rows:
        case = cases[row["uid"]]
        law = network(case.family, case.root)
        ep = Episode(law.draw(case.root), law, Limits(credits=row["budget"]), Weights())
        ref = Reference(law)
        folder = episodes / row["key"]
        for i, trace in enumerate(row["turns"]):
            if ep.terminal is not None:
                raise ValueError("persisted generation after terminal")
            seg = json.loads((folder / f"step-{i}.json").read_bytes())
            prompt = r.prompt(ep.view)
            if seg["prompt"] != prompt or len(seg["ids"]) != len(seg["logprobs"]):
                raise ValueError("private receipt does not align with policy view")
            if trace["q"] != float(ref.at(ep.view).posterior):
                raise ValueError("posterior diagnostic mismatch")
            ep.step(i, r.receipt(prompt, seg["ids"], seg["reason"]))
        s = ep.terminal
        if s is None:
            raise ValueError("missing terminal record")
        if (s.y, s.p_thousandths, s.credits_spent, s.generated_tokens, s.reason) != (
            row["y"],
            row["p"],
            row["spend"],
            row["tokens"],
            row["reason"],
        ):
            raise ValueError("terminal reconstruction mismatch")
        brier = (
            (Fraction(row["p"], 1000) - s.y) ** 2
            if row["p"] is not None
            else Fraction(1)
        )
        utility = (
            -brier
            - Fraction(s.credits_spent, 100)
            - Fraction(s.generated_tokens, 25600)
            if row["p"] is not None
            else Fraction(-21, 10)
        )
        if float(utility) != row["reward"] or float(brier) != row["brier"]:
            raise ValueError("independent scorer disagrees")
        rewards.append(float(utility))
        tokens += s.generated_tokens
        turns += len(ep.steps)
        reasons[s.reason] += 1
    return dict(
        episodes=len(rows),
        turns=turns,
        generated_tokens=tokens,
        reasons=dict(reasons),
        mean_reward=sum(rewards) / len(rewards),
    )


def check_panel(rows, cases, family_counts, arm):
    """Verify the full per-arm denominator independently from evaluation outputs."""
    used = Counter()
    expected = set()
    for case in cases:
        if used[case.family] < family_counts[case.family]:
            used[case.family] += 1
            expected.update((case.uid, case.family, b) for b in BUDGETS)
    actual = {(r["uid"], r["family"], r["budget"]) for r in rows}
    if (
        used != Counter(family_counts)
        or len(rows) != len(actual)
        or expected != actual
        or any(r["arm"] != arm for r in rows)
    ):
        raise ValueError("episode coverage differs from frozen worlds, budgets or arm")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("partition", choices=["base-dev", "iid", "ood"])
    args = cli.parse_args()
    r = Renderer()
    if args.partition == "base-dev":
        folder = HOME / "diagnostics"
        cases = {c.uid: c for c in load_panel("dev")}
        checks = {
            "base": verify_rows(
                json.loads((folder / "base-dev.json").read_bytes()),
                cases,
                folder / "base-dev-episodes",
                r,
            )
        }
    else:
        folder = HOME / "evaluation" / args.partition
        cases = {c.uid: c for c in load_panel(args.partition, evaluation=True)}
        freeze = json.loads((HOME / "evaluation-freeze.json").read_bytes())
        checks = {}
        for p in folder.glob("*.json"):
            if p.stem.startswith("control-"):
                continue
            rows = json.loads(p.read_bytes())
            check_panel(rows, cases.values(), freeze["counts"][args.partition], p.stem)
            checks[p.stem] = verify_rows(rows, cases, folder / "episodes", r)
        if set(checks) != set(freeze["arms"]):
            raise ValueError("incomplete frozen arm coverage")
    save(HOME / "archive" / f"verified-{args.partition}.json", checks)
    print(
        "Independent replay verified",
        sum(x["episodes"] for x in checks.values()),
        "episodes",
    )


if __name__ == "__main__":
    main()
