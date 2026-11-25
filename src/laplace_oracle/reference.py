"""Exact finite-horizon decision rule and evidence-only baselines."""

import json
from dataclasses import dataclass
from fractions import Fraction
from random import Random

from .benchmark import Network
from .protocol import Observation

Evidence = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Decision:
    posterior: Fraction
    stop_loss: Fraction
    buy_losses: tuple[tuple[str, Fraction], ...]

    @property
    def best(self) -> tuple[Fraction, str | None]:
        # Stable public ID order, with stop preferred on a tie.
        loss, source = self.stop_loss, None
        for name, cost in self.buy_losses:
            if cost < loss:
                loss, source = cost, name
        return loss, source


class Reference:
    def __init__(self, law: Network):
        self.law = law
        self._masses: dict[Evidence, tuple[Fraction, Fraction]] = {}
        self._decisions: dict[tuple, Decision] = {}

    def masses(self, evidence: Evidence) -> tuple[Fraction, Fraction]:
        if evidence not in self._masses:
            total = positive = Fraction()
            for w, mass in self.law.joint:
                if all(w.reading(s) == b for s, b in evidence):
                    total += mass
                    positive += w.y * mass
            self._masses[evidence] = total, positive
        return self._masses[evidence]

    def decision(
        self, evidence: Evidence, credits: int, purchases: int, greedy: bool = False
    ) -> Decision:
        evidence = tuple(sorted(evidence))
        key = evidence, credits, purchases, greedy
        if key in self._decisions:
            return self._decisions[key]
        total, positive = self.masses(evidence)
        q = positive / total
        buy = []
        used = dict(evidence)
        if credits and purchases:
            for source in sorted(self.law.menu, key=lambda s: s.id):
                if source.price > credits or source.id in used:
                    continue
                loss = Fraction(source.price, 100)
                for bit in (0, 1):
                    observed = tuple(sorted((*evidence, (source.id, bit))))
                    mass, _ = self.masses(observed)
                    if mass:
                        child = self.decision(
                            observed,
                            credits - source.price,
                            0 if greedy else purchases - 1,
                        )
                        loss += mass / total * child.best[0]
                buy.append((source.id, loss))
        result = Decision(q, q * (1 - q), tuple(buy))
        self._decisions[key] = result
        return result

    def at(self, view: Observation, greedy: bool = False) -> Decision:
        evidence = tuple((h.source, h.reading) for h in view.history)
        return self.decision(
            evidence, view.remaining_credits, view.remaining_purchases, greedy
        )

    def action(self, view: Observation, policy: str, rng: Random | None = None) -> str:
        decision = self.at(view, greedy=policy == "greedy")
        if policy in ("exact", "greedy"):
            source = decision.best[1]
        elif policy == "prior":
            source = None
        elif policy == "fixed":
            source = min(((s.price, s.id) for s in view.sources), default=(0, None))[1]
        elif policy == "random" and rng is not None:
            source = rng.choice([None, *(s.id for s in view.sources)])
        else:
            raise ValueError("unknown policy or missing RNG")
        return wire(decision.posterior, source)


def wire(q: Fraction, source: str | None) -> str:
    value = round(1000 * q)  # exact ties to even
    p = f"{value // 1000}.{value % 1000:03}"
    obj = (
        {"action": "stop", "p": p}
        if source is None
        else {"action": "query", "source": source, "p": p}
    )
    return json.dumps(obj, separators=(",", ":"))
