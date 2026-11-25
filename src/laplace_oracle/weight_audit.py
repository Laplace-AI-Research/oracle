"""Check finite local adapter tensors and compare matched SFT/RL weights."""

import json
from pathlib import Path
from math import sqrt

import numpy as np
from safetensors import safe_open

from .learning import SEEDS
from .panels import HOME, save


def compare(first: Path, second: Path) -> dict:
    changed = total = 0
    difference = reference = 0.0
    with (
        safe_open(first, framework="numpy") as left,
        safe_open(second, framework="numpy") as right,
    ):
        if set(left.keys()) != set(right.keys()):
            raise ValueError("adapter structures differ")
        for key in left.keys():
            a, b = left.get_tensor(key), right.get_tensor(key)
            if (
                a.shape != b.shape
                or not np.isfinite(a).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError(f"invalid adapter tensor {key}")
            # Float64 accumulation separates a true parameter change from serialization effects.
            delta = b.astype(np.float64) - a
            difference += np.sum(delta * delta, dtype=np.float64)
            reference += np.sum(np.square(a, dtype=np.float64))
            changed += int(np.any(delta))
            total += a.size
        return dict(
            tensors=len(left.keys()),
            parameters=total,
            changed_tensors=changed,
            relative_parameter_l2=sqrt(difference / reference),
            all_finite=True,
        )


def run():
    result = {}
    for seed in SEEDS:
        sft = json.loads(
            (HOME / "selection" / str(seed) / "selected.json").read_bytes()
        )["name"]
        rl = json.loads((HOME / "models" / f"rl-{seed}" / "final.json").read_bytes())[
            "name"
        ]

        def local(name):
            return (
                HOME / "delivery" / name / "export" / name / "adapter_model.safetensors"
            )

        result[str(seed)] = compare(local(sft), local(rl))
    save(HOME / "report" / "adapter-audit.json", result)
    return result


if __name__ == "__main__":
    print(run())
