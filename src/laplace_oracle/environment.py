"""Single-host, in-process episode. Only Observation crosses into the policy."""

from dataclasses import dataclass, replace
from threading import Lock
from typing import Protocol

from .protocol import InvalidAction, Observation, Purchase, Query, Source, Stop, parse
from .sampler import Receipt
from .scoring import Score, Weights, score
from .world import Law, generate


class PotentialReadings(Protocol):
    @property
    def y(self) -> int: ...

    def reading(self, source: str) -> int: ...


class PublicLaw(Protocol):
    @property
    def description(self) -> str: ...

    @property
    def prior(self) -> float: ...

    @property
    def menu(self) -> tuple[Source, ...]: ...


@dataclass(frozen=True)
class Limits:
    credits: int = 4
    tokens: int = 512
    purchases: int = 8
    per_turn: int = 128
    context: int = 4096

    def __post_init__(self) -> None:
        for n, cap in ((self.credits, 8), (self.tokens, 512), (self.purchases, 8)):
            if type(n) is not int or not 0 <= n <= cap:
                raise ValueError("episode limit outside v1 caps")
        if any(type(n) is not int or n <= 0 for n in (self.per_turn, self.context)):
            raise ValueError("generation and context limits must be positive")


@dataclass(frozen=True)
class Transition:
    view: Observation
    done: bool


@dataclass(frozen=True)
class Step:
    receipt: Receipt
    transition: Transition


class Episode:
    @classmethod
    def reset(cls, seed: int, law: Law = Law(), limits: Limits = Limits(),
              weights: Weights = Weights()) -> "Episode":
        """Allocate a fresh ledger and sample all potential readings exactly once."""
        return cls(generate(seed, law), law, limits, weights)

    def __init__(self, world: PotentialReadings, law: PublicLaw, limits: Limits, weights: Weights) -> None:
        self.world = world
        self.limits = limits
        self.weights = weights
        self._sources = law.menu
        self._steps: list[Step] = []
        self._step_lock = Lock()
        self.terminal: Score | None = None
        self.view = Observation(
            "oracle.v1", "Will the synthetic indicator be on?", law.prior, law.description,
            self._menu(limits.credits, limits.purchases, ()),
            limits.credits, limits.tokens, limits.purchases, (),
        )
        if not limits.tokens:
            self.terminal = self._score(self.view, "tokens_exhausted")

    def _menu(self, credits: int, purchases: int,
              history: tuple[Purchase, ...]) -> tuple[Source, ...]:
        if not credits or not purchases:
            return ()
        used = {item.source for item in history}
        return tuple(s for s in self._sources if s.id not in used and s.price <= credits)

    @property
    def steps(self) -> tuple[Step, ...]:
        return tuple(self._steps)

    @property
    def max_tokens(self) -> int:
        return min(self.limits.per_turn, self.view.remaining_tokens)

    def _score(self, view: Observation, reason: str, p: int | None = None) -> Score:
        return score(reason, p, self.world.y,
                     self.limits.credits - view.remaining_credits,
                     self.limits.tokens - view.remaining_tokens, self.weights)

    def step(self, step_id: int, receipt: Receipt) -> Transition:
        """Accept the next host receipt, or return the original result for a retry."""
        with self._step_lock:
            if type(step_id) is not int or not 0 <= step_id <= len(self._steps):
                raise ValueError("expected a consecutive episode-local step ID")
            if step_id < len(self._steps):
                previous = self._steps[step_id]
                if previous.receipt != receipt:
                    raise ValueError("conflicting receipt for replayed step")
                return previous.transition
            if self.terminal is not None:
                raise ValueError("episode already finished")

            view, terminal = self._advance(receipt)
            result = Transition(view, terminal is not None)
            self._steps.append(Step(receipt, result))
            self.view, self.terminal = view, terminal
            return result

    def _advance(self, receipt: Receipt) -> tuple[Observation, Score | None]:
        n = len(receipt.output_ids)
        if n > self.max_tokens:
            raise ValueError("sampler exceeded its generation allowance")
        view = replace(self.view, remaining_tokens=self.view.remaining_tokens - n)
        if receipt.truncated:
            return view, self._score(view, "truncated")
        try:
            action = parse(receipt.final)
            if isinstance(action, Stop):
                return view, self._score(view, "stop", action.p)
            view = self._buy(view, action)
        except InvalidAction as exc:
            return view, self._score(view, str(exc))
        if view.remaining_tokens == 0:
            return view, self._score(view, "tokens_exhausted")
        return view, None

    def _buy(self, view: Observation, action: Query) -> Observation:
        source = next((s for s in view.sources if s.id == action.source), None)
        if source is None:
            raise InvalidAction("unavailable source")
        credits = view.remaining_credits - source.price
        purchases = view.remaining_purchases - 1
        p = f"{action.p // 1000}.{action.p % 1000:03}"
        entry = Purchase(source.id, p, self.world.reading(source.id), source.price, credits)
        history = (*view.history, entry)
        return replace(view, sources=self._menu(credits, purchases, history),
                       remaining_credits=credits, remaining_purchases=purchases, history=history)
