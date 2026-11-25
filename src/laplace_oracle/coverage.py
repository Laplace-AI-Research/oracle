"""Count persisted sampler requests, returned IDs and ambiguous attempts by stage."""

from collections import Counter
import json

from .panels import HOME, save


def coverage():
    groups = {}
    for stage in (
        "models",
        "selection",
        "diagnostics",
        "secondary",
        "evaluation-design",
        "evaluation",
    ):
        counts = Counter()
        ambiguous = []
        for request in (HOME / stage).rglob("dispatch-*.json"):
            counts["dispatches"] += 1
            step = request.with_name(request.name.replace("dispatch-", "step-", 1))
            if not step.exists():
                ambiguous.append(str(request.relative_to(HOME)))
                continue
            receipt = json.loads(step.read_bytes())
            if len(receipt["ids"]) != len(receipt["logprobs"]):
                raise ValueError("missing behavior token accounting")
            counts["responses"] += 1
            counts["input_tokens"] += len(receipt["prompt"])
            counts["sampled_tokens"] += len(receipt["ids"])
        groups[stage] = dict(counts=dict(counts), ambiguous=ambiguous)
    save(HOME / "report" / "sampler-coverage.json", groups)
    return groups


if __name__ == "__main__":
    report = coverage()
    print(
        {
            k: dict(
                responses=v["counts"].get("responses", 0), ambiguous=len(v["ambiguous"])
            )
            for k, v in report.items()
        }
    )
