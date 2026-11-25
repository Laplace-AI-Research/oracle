"""Small binary DAGs for the structural generalization experiment."""

import json
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
from itertools import permutations, product
from random import Random

from .protocol import Source

VERSION = "oracle.dag.v1"
TRAIN_FAMILIES = ("independent", "shared", "common")
OOD_FAMILIES = ("xor", "switch")
BUDGETS = (0, 2, 4, 8)


def compact(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def digest(value: object) -> str:
    return sha256(compact(value).encode()).hexdigest()


def stream(root: str, purpose: str) -> Random:
    return Random(bytes.fromhex(digest([VERSION, root, purpose])))


@dataclass(frozen=True)
class Node:
    name: str
    parents: tuple[str, ...]
    # Probability of one in integer thousandths, indexed by parent bits.
    table: tuple[int, ...]
    mechanism: str

    def at(self, assignment: dict[str, int]) -> int:
        index = 0
        for parent in self.parents:
            index = 2 * index + assignment[parent]
        return self.table[index]


@dataclass(frozen=True)
class Realization:
    y: int
    readings: tuple[tuple[str, int], ...]

    def reading(self, source: str) -> int:
        return dict(self.readings)[source]


@dataclass(frozen=True)
class Network:
    nodes: tuple[Node, ...]
    menu: tuple[Source, ...]

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for node in self.nodes:
            if node.name in seen or not set(node.parents) <= seen:
                raise ValueError("invalid topological order or duplicate node")
            if (
                len(set(node.parents)) != len(node.parents)
                or len(node.table) != 2 ** len(node.parents)
                or any(type(p) is not int or not 0 <= p <= 1000 for p in node.table)
            ):
                raise ValueError("invalid binary CPT")
            seen.add(node.name)
        ids = [s.id for s in self.menu]
        if (
            "Y" not in seen
            or "Y" in ids
            or not set(ids) <= seen
            or len(set(ids)) != len(ids)
            or any(type(s.price) is not int or not 0 <= s.price <= 8 for s in self.menu)
        ):
            raise ValueError("invalid target or source menu")

    @cached_property
    def joint(self) -> tuple[tuple[Realization, Fraction], ...]:
        mass: dict[Realization, Fraction] = {}
        for bits in product((0, 1), repeat=len(self.nodes)):
            assignment = dict(zip((n.name for n in self.nodes), bits, strict=True))
            weight = 1
            for node in self.nodes:
                p = node.at(assignment)
                weight *= p if assignment[node.name] else 1000 - p
            if weight:
                world = self.realize(assignment)
                mass[world] = mass.get(world, Fraction()) + Fraction(
                    weight, 1000 ** len(bits)
                )
        return tuple(mass.items())

    def realize(self, assignment: dict[str, int]) -> Realization:
        return Realization(
            assignment["Y"], tuple((s.id, assignment[s.id]) for s in self.menu)
        )

    def draw(self, root: str) -> Realization:
        assignment: dict[str, int] = {}
        for node in self.nodes:
            assignment[node.name] = int(
                stream(root, f"draw/{node.name}").randrange(1000) < node.at(assignment)
            )
        return self.realize(assignment)

    @cached_property
    def prior(self) -> float:
        return float(sum(w.y * mass for w, mass in self.joint))

    @cached_property
    def description(self) -> str:
        parts = [
            "All nodes are bits. Each row gives P(node=1) in lexicographic parent-bit order."
        ]
        for n in self.nodes:
            parents = ",".join(n.parents)
            probs = ",".join(f"{p / 1000:g}" for p in n.table)
            parts.append(f"{n.name}({parents})=[{probs}]")
        return " ".join(parts)

    def signature(self, level: str) -> str:
        """Canonicalize role-preserving relabelings and CPT parent permutations."""
        sources = {s.id: s.price for s in self.menu}
        groups = (
            ("Y",),
            tuple(sorted(sources)),
            tuple(
                n.name for n in self.nodes if n.name != "Y" and n.name not in sources
            ),
        )
        variants = []
        by_name = {n.name: n for n in self.nodes}
        for perm in product(*(permutations(g) for g in groups)):
            names = sum(perm, ())
            position = {n: i for i, n in enumerate(names)}
            rows = []
            for name in names:
                n = by_name[name]
                ordered = sorted(n.parents, key=position.__getitem__)
                row = [tuple(position[p] for p in ordered)]
                if level in ("mechanism", "parameters"):
                    row.append(n.mechanism)
                if level == "parameters":
                    row.extend(
                        [
                            sources.get(name),
                            tuple(
                                n.at(dict(zip(ordered, bits)))
                                for bits in product((0, 1), repeat=len(ordered))
                            ),
                        ]
                    )
                rows.append(row)
            variants.append(compact([list(map(len, groups)), rows]))
        return digest(min(variants))


def network(family: str, root: str) -> Network:
    params = stream(root, "parameters")
    layout = stream(root, "render")
    ids = layout.sample(list("ABCDEFGJ"), 3)
    a, b, c = ids
    prior = params.randint(150, 850)
    strong, other = params.randint(700, 980), params.randint(505, 975)

    def root_bit(name: str, p: int) -> Node:
        return Node(name, (), (p,), "bernoulli")

    def sensor(name: str, parent: str, accuracy: int) -> Node:
        return Node(
            name,
            (parent,),
            (1000 - accuracy, accuracy),
            "copy" if accuracy == 1000 else "noisy-copy",
        )

    if family == "independent":
        nodes = [root_bit("Y", prior), sensor(a, "Y", strong), sensor(b, "Y", other)]
    elif family == "shared":
        fidelity = params.choice((1000, 1000, other))
        nodes = [root_bit("Y", prior), sensor(a, "Y", strong), sensor(b, a, fidelity)]
    elif family == "common":
        nodes = [
            root_bit("H", prior),
            sensor("Y", "H", params.randint(620, 960)),
            sensor(a, "H", strong),
            sensor(b, "H", other),
        ]
    elif family == "xor":
        noise = params.randint(0, 125)
        nodes = [
            root_bit(a, prior),
            root_bit(b, params.randint(300, 700)),
            Node("Y", (a, b), (noise, 1000 - noise, 1000 - noise, noise), "noisy-xor"),
        ]
    elif family == "switch":
        nodes = [
            root_bit("Y", prior),
            root_bit("H", params.randint(250, 750)),
            Node(a, ("H", "Y"), (1000 - strong, strong, 500, 500), "switch"),
            Node(b, ("H", "Y"), (500, 500, 1000 - other, other), "switch"),
            sensor(c, a, 1000),
        ]
    else:
        raise ValueError(f"unknown family {family}")
    ids = ids[: 3 if family == "switch" else 2]
    menu = [Source(name, params.choice((1, 2, 3, 4))) for name in ids]
    layout.shuffle(menu)
    return Network(tuple(nodes), tuple(menu))
