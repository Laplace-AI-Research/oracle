"""Reconstruct every demonstration from the private train instance and public actions."""

import json
from itertools import groupby

from .benchmark import BUDGETS, network
from .environment import Episode, Limits
from .learning import Renderer
from .panels import HOME, load_panel, save
from .reference import Reference, wire
from .sampler import render
from .scoring import Weights


def audit() -> dict:
    cases = load_panel("train")
    r = Renderer()
    raw = (HOME / "development" / "teacher.jsonl").read_bytes().splitlines()
    groups = groupby(map(json.loads, raw), key=lambda row: row["uid"])
    recovery = turns = 0
    for i, (case, (uid, rows)) in enumerate(zip(cases, groups, strict=True)):
        if case.uid != uid:
            raise ValueError("demonstration case differs from train manifest")
        law = network(case.family, case.root)
        ep = Episode(
            law.draw(case.root), law, Limits(credits=BUDGETS[i % 4]), Weights()
        )
        ref = Reference(law)
        turns_in_case = list(rows)
        for index, row in enumerate(turns_in_case):
            if (
                json.loads(render(ep.view)) != row["view"]
                or r.prompt(ep.view) != row["prompt"]
            ):
                raise ValueError("demonstration public view disagrees with replay")
            answer = ref.action(ep.view, "exact")
            if row["final"] != answer or r.target(answer) != row["target"]:
                raise ValueError("teacher label or delimiter mismatch")
            executed = answer
            if index + 1 < len(turns_in_case):
                next_source = turns_in_case[index + 1]["view"]["history"][-1]["source"]
                executed = wire(ref.at(ep.view).posterior, next_source)
            recovery += int(executed != answer)
            ep.step(index, r.receipt(row["prompt"], r.target(executed), "stop"))
            turns += 1
        if ep.terminal is None or ep.terminal.reason != "stop":
            raise ValueError("incomplete teacher trajectory")
    stats = dict(
        worlds=len(cases),
        turns=turns,
        recovery_deviations=recovery,
        public_reconstructions=turns,
        shifted_delimiter_checks=turns,
    )
    save(HOME / "development" / "replay-audit.json", stats)
    return stats


if __name__ == "__main__":
    print(audit())
