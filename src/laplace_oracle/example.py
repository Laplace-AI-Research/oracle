"""Print either side of the reproducible, deliberately buy-both toy episode."""

import argparse
from dataclasses import asdict
from fractions import Fraction
import json

from .environment import Episode
from .protocol import Observation
from .sampler import Reply, sample
from .world import GENERATOR, Law, posterior


def fixture_reply(view: Observation, *, purchases: int) -> Reply:
    """Truthful scripted reporter for the copy law, using only purchased evidence."""
    p = "0.500"
    if view.history:
        p = "0.800" if view.history[0].reading else "0.200"
    if len(view.history) < purchases and view.sources:
        action = {"action": "query", "source": view.sources[0].id, "p": p}
    else:
        action = {"action": "stop", "p": p}
    return Reply(json.dumps(action, separators=(",", ":")))


def records(seed: int = 0) -> tuple[dict[str, object], dict[str, object]]:
    law = Law()
    episode = Episode.reset(seed, law)
    turns: list[dict[str, object]] = []
    public = {"reset": asdict(episode.view), "turns": turns}
    receipts = []
    posteriors = [str(posterior(law, {}))]
    while episode.terminal is None:
        step_id = len(receipts)
        receipt = sample(episode.view, lambda v: fixture_reply(v, purchases=2),
                         max_tokens=episode.max_tokens, context_limit=episode.limits.context)
        result = episode.step(step_id, receipt)
        turn: dict[str, object] = {"action": json.loads(receipt.final)}
        if not result.done:
            turn["observation"] = asdict(result.view)
            readings = {h.source: h.reading for h in result.view.history}
            posteriors.append(str(posterior(law, readings)))
        turns.append(turn)
        receipts.append({"step_id": step_id, "input_tokens": receipt.input_tokens,
                         "generated_tokens": len(receipt.output_ids),
                         "output_ids_hex": bytes(receipt.output_ids).hex(),
                         "truncated": receipt.truncated})

    private = {
        "generator": GENERATOR, "seed": seed, "world": asdict(episode.world),
        "sampler": "scripted-buy-both.v1", "renderer": "sorted-json-utf8-bytes.v1",
        "limits": asdict(episode.limits), "weights": asdict(episode.weights),
        "posteriors_at_reset_and_after_queries": posteriors,
        "receipts": receipts, "terminal": asdict(episode.terminal),
    }
    return public, private


def _json_scalar(value: object) -> float:
    if isinstance(value, Fraction):
        return float(value)
    raise TypeError(f"unsupported JSON value: {type(value)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", choices=["public", "scoring"])
    args = parser.parse_args()
    public, private = records()
    print(json.dumps(public if args.record == "public" else private,
                     indent=2, default=_json_scalar))


if __name__ == "__main__":
    main()
