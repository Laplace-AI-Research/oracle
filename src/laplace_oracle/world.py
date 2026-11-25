"""Phase 1 laws, potential outcomes and exact finite enumeration."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
from random import Random
from typing import Iterator, Mapping

from .protocol import Source

GENERATOR = "oracle.two-sensor.v1"
ACCURACY = Fraction(4, 5)


@dataclass(frozen=True)
class Law:
    independent: bool = False
    price_a: int = 2
    price_b: int = 2

    def __post_init__(self) -> None:
        for price in (self.price_a, self.price_b):
            if type(price) is not int or price < 0:
                raise ValueError("prices must be nonnegative integer credits")

    @property
    def prior(self) -> float:
        return 0.5

    @property
    def menu(self) -> tuple[Source, ...]:
        return (Source("A", self.price_a), Source("B", self.price_b))

    @property
    def description(self) -> str:
        second = (
            "B independently equals Y with probability 0.8 conditional on Y."
            if self.independent else "B copies A exactly."
        )
        return f"Y is a fair bit. A equals Y with probability 0.8. {second}"


@dataclass(frozen=True)
class World:
    y: int
    a: int
    b: int

    def reading(self, source: str) -> int:
        return {"A": self.a, "B": self.b}[source]


def generate(seed: int, law: Law) -> World:
    def draw(node: str, denominator: int) -> int:
        key = f"{GENERATOR}/{seed}/{node}".encode("ascii")
        return Random(sha256(key).digest()).randrange(denominator)

    y = draw("Y", 2)

    def sensor(node: str) -> int:
        correct = draw(node, ACCURACY.denominator) < ACCURACY.numerator
        return y if correct else 1 - y

    a = sensor("A")
    return World(y, a, sensor("B") if law.independent else a)


def joint(law: Law) -> Iterator[tuple[World, Fraction]]:
    for y, a, b in product((0, 1), repeat=3):
        if not law.independent and b != a:
            continue
        mass = Fraction(1, 2) * (ACCURACY if a == y else 1 - ACCURACY)
        if law.independent:
            mass *= ACCURACY if b == y else 1 - ACCURACY
        yield World(y, a, b), mass


def posterior(law: Law, readings: Mapping[str, int]) -> Fraction:
    total = positive = Fraction(0)
    for world, mass in joint(law):
        if all(world.reading(source) == bit for source, bit in readings.items()):
            total += mass
            positive += world.y * mass
    if not total:
        raise ValueError("observations have zero mass under this law")
    return positive / total
