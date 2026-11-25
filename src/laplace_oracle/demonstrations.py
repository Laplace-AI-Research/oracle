"""Build and verify teacher turns from the training panel only."""

import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256

from .benchmark import BUDGETS, compact, network, stream
from .environment import Episode, Limits
from .learning import Renderer, shifted
from .panels import HOME, load_panel, save, write_once
from .reference import Reference, wire
from .scoring import Weights


def build() -> dict:
    renderer = Renderer()
    rows = []
    counts: Counter = Counter()
    context_max = 0
    target_count = input_count = 0
    for i, case in enumerate(load_panel("train")):
        law = network(case.family, case.root)
        rng = stream(case.root, "teacher-prefix")
        episode = Episode(
            law.draw(case.root), law, Limits(credits=BUDGETS[i % 4]), Weights()
        )
        reference = Reference(law)
        recovery = bool(episode.view.sources) and rng.random() < 0.2
        while episode.terminal is None:
            view = episode.view
            prompt = renderer.prompt(view)
            final = reference.action(view, "exact")
            target = renderer.target(final)
            pos = shifted(prompt, target)
            assert pos.targets[-len(target) :] == target
            assert pos.weights == [0.0] * (len(prompt) - 1) + [1.0] * len(target)
            rows.append(
                compact(
                    dict(
                        uid=case.uid,
                        family=case.family,
                        view=asdict(view),
                        prompt=prompt,
                        target=target,
                        teacher="exact-evidence-v1",
                        final=final,
                        recovery_prefix=recovery and bool(view.history),
                    )
                )
            )
            counts[json.loads(final)["action"]] += 1
            target_count += len(target)
            input_count += len(prompt)
            context_max = max(context_max, len(prompt) + len(target))
            actual = final
            if recovery and not view.history:
                actual = wire(reference.at(view).posterior, rng.choice(view.sources).id)
            episode.step(
                len(episode.steps),
                renderer.receipt(prompt, renderer.target(actual), "stop"),
            )
    encoded = ("\n".join(rows) + "\n").encode()
    write_once(HOME / "development" / "teacher.jsonl", encoded)
    summary = dict(
        turns=len(rows),
        actions=dict(counts),
        max_context=context_max,
        target_tokens=target_count,
        prompt_tokens=input_count,
        sha256=sha256(encoded).hexdigest(),
    )
    save(HOME / "development" / "teacher-summary.json", summary)
    return summary


if __name__ == "__main__":
    print(build())
