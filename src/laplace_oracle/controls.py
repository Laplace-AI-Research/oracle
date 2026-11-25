"""Matched development diagnostics with known posteriors under information masking."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from .benchmark import Network, Node, Realization, digest
from .environment import Episode, Limits
from .hosted import sample_one, service
from .learning import MODEL, Renderer
from .panels import HOME, save
from .protocol import InvalidAction, Query, Source, parse
from .reference import wire
from .sampler import Receipt
from .scoring import Weights


def probability(fidelities: tuple[Fraction, ...], bits: tuple[int, ...]) -> Fraction:
    weights = []
    for target in (0, 1):
        total = Fraction()
        for f in fidelities:
            likelihood = Fraction(1)
            for bit in bits:
                likelihood *= f if target == bit else 1 - f
            total += likelihood
        weights.append(total)
    return weights[1] / sum(weights)


def inputs():
    """Visible and masked laws have matched settings, potential bits and prices."""
    reliabilities = (Fraction(3, 5), Fraction(9, 10))
    for reliability in reliabilities:
        f = int(1000 * reliability)
        for labels in (("A", "B"), ("F", "D")):
            a, b = labels
            law = Network(
                (
                    Node("Y", (), (500,), "bernoulli"),
                    Node(a, ("Y",), (1000 - f, f), "noisy-copy"),
                    Node(b, ("Y",), (1000 - f, f), "noisy-copy"),
                ),
                (Source(a, 2), Source(b, 2)),
            )
            for bits in ((), (1,), (1, 1), (1, 0)):
                for masked in (False, True):
                    possibilities = reliabilities if masked else (reliability,)
                    desc = (
                        f"Y is fair. Given Y and a common sensor accuracy F, {a} and {b} "
                        "match Y independently with probability F. "
                        + (
                            "F is equally likely to be 0.6 or 0.9 and is unobserved."
                            if masked
                            else f"F is {float(reliability):.1f}."
                        )
                    )
                    readings = tuple(zip(labels, (*bits, 0, 0)))
                    ep = Episode(Realization(1, readings), law, Limits(), Weights())
                    # The prefix reports the belief available under this information condition.
                    for index in range(len(bits)):
                        final = wire(
                            probability(possibilities, bits[:index]), labels[index]
                        )
                        # All arms share these symbolic prefixes and the same remaining budgets.
                        ep.step(index, Receipt(final.encode(), (), 0, False))
                    view = replace(ep.view, law=desc)
                    yield (
                        dict(
                            fidelity=float(reliability),
                            labels=labels,
                            bits=bits,
                            masked=masked,
                        ),
                        view,
                        probability(possibilities, bits),
                    )


def evaluate_controls(client, renderer: Renderer, arm: str, folder: Path) -> list:
    results = []
    # Merge repeated public inputs, particularly the hidden fidelity counterfactuals.
    for condition, view, q in inputs():
        prompt = renderer.prompt(view)
        key = digest(prompt)
        dest = folder / arm / f"{key}.json"
        if not dest.exists():
            save(dest, sample_one(client, renderer, prompt, 128, 0, 173))
        row = json.loads(dest.read_bytes())
        receipt = renderer.receipt(prompt, row["ids"], row["reason"])
        try:
            if receipt.truncated:
                raise InvalidAction("truncated")
            action = parse(receipt.final)
            p = action.p / 1000
            source = action.source if isinstance(action, Query) else None
            valid = source is None or source in {s.id for s in view.sources}
        except InvalidAction:
            p, source, valid = None, None, False
        results.append(
            dict(
                **condition,
                q=float(q),
                p=p,
                purchase=source,
                valid=valid,
                squared_posterior_error=(p - float(q)) ** 2 if valid else None,
            )
        )
    save(folder / f"{arm}-summary.json", results)
    return results


if __name__ == "__main__":
    with service("base-information-controls") as svc:
        sampler = svc.create_sampling_client(base_model=MODEL).result()
        fn = HOME / "diagnostics" / "information"
        results = evaluate_controls(sampler, Renderer(), "base", fn)
        print("Scored matched information conditions:", len(results))
