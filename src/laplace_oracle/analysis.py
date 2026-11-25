"""Paired, family-balanced inference and descriptive diagnostics for frozen runs."""

import json
from collections import Counter, defaultdict
from math import log
from operator import itemgetter
from random import Random
from statistics import mean

import numpy as np

from .benchmark import BUDGETS
from .learning import SEEDS
from .panels import HOME, save


def intervals(values: np.ndarray) -> list[float]:
    return np.quantile(values, [0.025, 0.975]).tolist()


def conditional_reward(row: dict) -> float:
    """Integrate over Y given the public history while keeping actual costs fixed."""
    if row["p"] is None:
        return row["reward"]
    q = row["turns"][-1]["q"]
    expected_brier = q * (1 - q) + (row["p"] / 1000 - q) ** 2
    return row["reward"] + row["brier"] - expected_brier


def paired(
    arms: dict[str, list[dict]], seeds=SEEDS, metric=itemgetter("reward")
) -> dict:
    """One observation per world and seed, with budgets nested in each world."""
    families = defaultdict(dict)
    seed_means = defaultdict(list)
    values = {}
    for seed in seeds:
        a, b = arms[f"sft-{seed}"], arms[f"rl-{seed}"]

        def index(rows):
            mapping = {(r["family"], r["uid"], r["budget"]): r for r in rows}
            if len(mapping) != len(rows):
                raise ValueError("duplicate paired result")
            return mapping

        left, right = index(a), index(b)
        if left.keys() != right.keys() or (values and left.keys() != values.keys()):
            raise ValueError("paired panel coverage mismatch")
        values = left
        groups = defaultdict(dict)
        for key, first in left.items():
            other = right[key]
            if other["y"] != first["y"]:
                raise ValueError("mismatched potential outcomes")
            family, uid, budget = key
            groups[family, uid][budget] = metric(other) - metric(first)
        by_family = defaultdict(list)
        for (family, uid), budgets in groups.items():
            if set(budgets) != set(BUDGETS):
                raise ValueError("missing budget")
            effect = mean(budgets.values())
            families[family].setdefault(uid, []).append(effect)
            by_family[family].append(effect)
        seed_means[seed] = mean(mean(v) for v in by_family.values())
    rng = np.random.default_rng(781)
    draws = np.zeros(4000)
    nested = np.zeros(4000)
    seed_draws = rng.integers(len(seeds), size=(4000, len(seeds)))
    slices = {}
    for family, worlds in sorted(families.items()):
        matrix = np.array([worlds[k] for k in sorted(worlds)])
        pick = rng.integers(len(worlds), size=(4000, len(worlds)))
        replicates = matrix[pick].mean(axis=1)
        family_draws = replicates.mean(axis=1)
        draws += family_draws / len(families)
        nested += np.take_along_axis(replicates, seed_draws, axis=1).mean(axis=1) / len(
            families
        )
        slices[family] = dict(
            worlds=len(worlds), delta=float(matrix.mean()), ci=intervals(family_draws)
        )
    return dict(
        delta=mean(seed_means.values()),
        ci_world=intervals(draws),
        ci_world_seed=intervals(nested),
        by_seed=dict(seed_means),
        by_family=slices,
        practical=0.01,
    )


def summary(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["p"] is not None]
    invalid_loss = -log(1e-6)
    bins = [[] for _ in range(10)]
    log_losses = []
    for r in rows:
        if r["p"] is None:
            log_losses.append(invalid_loss)
        else:
            p = r["p"] / 1000
            bins[min(9, int(10 * p))].append((p, r["y"]))
            clipped = min(1 - 1e-6, max(1e-6, p))
            log_losses.append(-log(clipped if r["y"] else 1 - clipped))
    calibration = [
        dict(
            bin=i,
            n=len(b),
            prediction=mean(p for p, _ in b),
            frequency=mean(y for _, y in b),
        )
        for i, b in enumerate(bins)
        if b
    ]

    def conditional(items):
        return mean(items) if items else None

    valid_forecasts = [r["p"] / 1000 for r in valid]
    base_rate = conditional([r["y"] for r in valid])
    results = dict(
        attempts=len(rows),
        valid=len(valid),
        valid_rate=len(valid) / len(rows),
        reward=mean(r["reward"] for r in rows),
        brier=mean(r["brier"] for r in rows),
        valid_brier=conditional([r["brier"] for r in valid]),
        logloss=mean(log_losses),
        valid_logloss=conditional(
            [
                loss
                for r, loss in zip(rows, log_losses, strict=True)
                if r["p"] is not None
            ]
        ),
        calibration=calibration,
        ece=sum(b["n"] * abs(b["prediction"] - b["frequency"]) for b in calibration)
        / len(valid)
        if valid
        else None,
        binned_resolution=sum(
            b["n"] * (b["frequency"] - base_rate) ** 2 for b in calibration
        )
        / len(valid)
        if valid
        else None,
        sharpness=float(np.var(valid_forecasts)) if valid else None,
        accuracy=conditional([int((r["p"] >= 500) == r["y"]) for r in valid]),
        all_accuracy=sum((r["p"] >= 500) == r["y"] for r in valid) / len(rows),
        spend=mean(r["spend"] for r in rows),
        purchases=mean(r["purchases"] for r in rows),
        stop_at_reset=mean(r["purchases"] == 0 and r["p"] is not None for r in rows),
        full_nonzero_budget=conditional(
            [r["spend"] == r["budget"] for r in rows if r["budget"]]
        ),
    )
    if "turns" in rows[0]:
        turns = [t for r in rows for t in r["turns"]]
        valid_last = [r["turns"][-1] for r in valid]
        results.update(
            reasons=dict(Counter(r["reason"] for r in rows)),
            tokens=mean(r["tokens"] for r in rows),
            token_quantiles=np.quantile(
                [r["tokens"] for r in rows], [0.5, 0.9, 0.99]
            ).tolist(),
            input_tokens=mean(
                sum(t["prompt_tokens"] for t in r["turns"]) for r in rows
            ),
            seconds=mean(sum(t["seconds"] for t in r["turns"]) for r in rows),
            posterior_mse=conditional(
                [(r["p"] / 1000 - r["turns"][-1]["q"]) ** 2 for r in valid]
            ),
            exact_readout_brier=conditional(
                [(r["turns"][-1]["q"] - r["y"]) ** 2 for r in valid]
            ),
            zero_evidence_penalty_reward=mean(
                -r["brier"] - r["tokens"] / 25600 if r["p"] is not None else -2.02
                for r in rows
            ),
            calls_per_episode=mean(len(r["turns"]) for r in rows),
            evidence_only_reward=mean(
                -r["brier"] - 0.01 * r["spend"] if r["p"] is not None else -2.08
                for r in rows
            ),
            voluntary_stops=sum(t["prior_sources"] > 0 for t in valid_last),
            forced_stops=sum(t["prior_sources"] == 0 for t in valid_last),
            early_regret=conditional(
                [t["early"] for t in valid_last if t["prior_sources"]]
            ),
            late_regret=conditional(
                [t["late"] for t in turns if t["late"] is not None]
            ),
            source_regret=conditional(
                [t["choice"] for t in turns if t["choice"] is not None]
            ),
        )
    return results


def shuffled_brier(arms: dict[str, list[dict]]) -> dict[str, float]:
    """Permute targets once per world within family; share the controls across arms and budgets."""
    truths = defaultdict(dict)
    for row in arms["base"]:
        truths[row["family"]][row["uid"]] = row["y"]
    labels = {}
    for family, worlds in sorted(truths.items()):
        ids = sorted(worlds)
        targets = [worlds[uid] for uid in ids]
        Random("oracle-shuffle-v1/" + family).shuffle(targets)
        labels.update(zip(ids, targets, strict=True))
    return {
        arm: mean(
            1.0 if r["p"] is None else (r["p"] / 1000 - labels[r["uid"]]) ** 2
            for r in rows
        )
        for arm, rows in arms.items()
    }


def analyze() -> dict:
    report = {}
    for split in ("iid", "ood"):
        folder = HOME / "evaluation" / split
        arms = {
            p.stem: json.loads(p.read_bytes()) for p in sorted(folder.glob("*.json"))
        }
        report[split] = dict(
            primary=paired(arms),
            posterior_integrated_secondary=paired(arms, metric=conditional_reward),
            arms={k: summary(v) for k, v in arms.items()},
            by_budget={
                k: {
                    str(b): summary([r for r in v if r["budget"] == b]) for b in BUDGETS
                }
                for k, v in arms.items()
            },
            by_family={
                k: {
                    f: summary([r for r in v if r["family"] == f])
                    for f in sorted({r["family"] for r in v})
                }
                for k, v in arms.items()
            },
        )
        report[split]["label_shuffled_brier"] = shuffled_brier(arms)
        points = [
            (name, b, stats)
            for name, table in report[split]["by_budget"].items()
            if not name.startswith("control-")
            for b, stats in table.items()
        ]

        def dominates(a, b):
            left = (a["brier"], a["spend"], a["tokens"])
            right = (b["brier"], b["spend"], b["tokens"])
            return all(x <= y for x, y in zip(left, right)) and left != right

        report[split]["nondominated"] = [
            dict(
                arm=name,
                budget=b,
                brier=stats["brier"],
                spend=stats["spend"],
                tokens=stats["tokens"],
            )
            for name, b, stats in points
            if not any(dominates(candidate, stats) for _, _, candidate in points)
        ]
    save(HOME / "report" / "scorecard.json", report)
    return report


if __name__ == "__main__":
    result = analyze()
    print("Structural OOD:", result["ood"]["primary"])
