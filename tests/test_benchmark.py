from fractions import Fraction
from itertools import product

import pytest

from laplace_oracle.benchmark import Network, Node, Source, network
from laplace_oracle.panels import build, load_panel
from laplace_oracle.reference import Reference


def test_xor_defeats_greedy():
    law = Network(
        (
            Node("A", (), (500,), "bit"),
            Node("B", (), (500,), "bit"),
            Node("Y", ("A", "B"), (0, 1000, 1000, 0), "xor"),
        ),
        (Source("A", 2), Source("B", 2)),
    )
    ref = Reference(law)
    assert ref.decision((), 4, 8, greedy=True).best == (Fraction(1, 4), None)
    assert ref.decision((), 4, 8).best == (Fraction(4, 100), "A")


def brute_two(law, budget):
    """Enumerate all contingent two-query policies directly over complete worlds."""
    outcomes = law.joint
    prices = {s.id: s.price for s in law.menu}
    risks = []
    for first in (None, *prices):
        if first and prices[first] > budget:
            continue
        second = next((k for k in prices if k != first), None)
        for branches in product((False, True), repeat=2):
            if any(branches) and (not first or sum(prices.values()) > budget):
                continue
            groups = {}
            cost = Fraction()
            for world, mass in outcomes:
                history = ()
                if first:
                    bit = world.reading(first)
                    history = (bit,)
                    cost += mass * prices[first] / 100
                    if branches[bit]:
                        history += (world.reading(second),)
                        cost += mass * prices[second] / 100
                t, y = groups.get(history, (0, 0))
                groups[history] = t + mass, y + mass * world.y
            risks.append(cost + sum(y * (1 - y / t) for t, y in groups.values()))
    return min(risks)


@pytest.mark.parametrize("family", ["independent", "common", "shared", "xor"])
def test_independent_exhaustive_reference(family):
    for i in range(4):
        law = network(family, str(i))
        assert sum(m for _, m in law.joint) == 1
        for budget in (0, 2, 4, 8):
            assert Reference(law).decision((), budget, 8).best[0] == brute_two(
                law, budget
            )


def test_canonical_signature_under_role_and_parent_reordering():
    n = Node
    first = Network(
        (
            n("A", (), (400,), "bit"),
            n("B", (), (650,), "bit"),
            n("Y", ("A", "B"), (0, 100, 800, 500), "joint"),
        ),
        (Source("A", 1), Source("B", 3)),
    )
    other = Network(
        (
            n("D", (), (650,), "bit"),
            n("C", (), (400,), "bit"),
            n("Y", ("D", "C"), (0, 800, 100, 500), "joint"),
        ),
        (Source("D", 3), Source("C", 1)),
    )
    for level in ("parameters", "mechanism", "topology"):
        assert first.signature(level) == other.signature(level)


def test_panels_replay_and_deny_training_access(tmp_path):
    counts = dict(train=9, rl=6, dev=6, iid=6, ood=6)
    assert build(tmp_path, counts) == build(tmp_path, counts)
    assert len(load_panel("train", tmp_path)) == 9
    with pytest.raises(ValueError):
        load_panel("ood", tmp_path)
    with pytest.raises(ValueError):
        load_panel("ood", tmp_path, evaluation=True)
    p = tmp_path / "development" / "train.jsonl"
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        load_panel("train", tmp_path)


def test_generator_matches_enumerated_joint_within_sampling_error():
    from collections import Counter
    from math import sqrt

    law = network("common", "simulation-fixture")
    n = 4096
    counts = Counter(law.draw(str(i)) for i in range(n))
    for world, mass in law.joint:
        p = float(mass)
        assert abs(counts[world] / n - p) <= 6 * sqrt(p * (1 - p) / n) + 1 / n


def test_structural_world_projection_excludes_the_realization():
    from dataclasses import asdict

    from laplace_oracle.environment import Episode, Limits
    from laplace_oracle.scoring import Weights

    law = network("switch", "public-law-fixture")
    yes = next(w for w, _ in law.joint if w.y)
    no = next(w for w, _ in law.joint if not w.y)
    views = [Episode(w, law, Limits(), Weights()).view for w in (yes, no)]
    assert views[0] == views[1]
    assert set(asdict(views[0])) == {
        "question",
        "prior",
        "history",
        "sources",
        "schema",
        "law",
        "remaining_tokens",
        "remaining_credits",
        "remaining_purchases",
    }


def test_sealed_panel_rejects_unbound_freeze(tmp_path):
    from laplace_oracle.panels import save

    counts = dict(train=3, rl=3, dev=3, iid=3, ood=2)
    build(tmp_path, counts)
    save(tmp_path / "evaluation-freeze.json", {"manifest_sha256": "unrelated"})
    with pytest.raises(ValueError, match="bind"):
        load_panel("ood", tmp_path, evaluation=True)


def test_masked_fidelity_is_marginalized_when_grading():
    pytest.importorskip("tinker")
    from laplace_oracle.controls import probability

    law = (Fraction(3, 5), Fraction(9, 10))
    assert probability(law, (1,)) == Fraction(3, 4)
    assert probability(law, (1, 1)) == Fraction(117, 134)
    assert probability(law, (1, 0)) == Fraction(1, 2)


def test_three_sensor_solver_against_complete_policy_trees():
    law = network("switch", "independent-solver-test-only")
    budget = 8
    prices = {s.id: s.price for s in law.menu}

    def trees(available, left):
        yield None
        for name in available:
            if prices[name] > left:
                continue
            children = list(trees(available - {name}, left - prices[name]))
            for zero in children:
                for one in children:
                    yield (name, zero, one)

    def evaluate(tree):
        leaves = {}
        cost = Fraction()
        for world, mass in law.joint:
            current = tree
            observations = []
            while current is not None:
                name, zero, one = current
                observation = world.reading(name)
                observations.append((name, observation))
                cost += mass * prices[name] / 100
                current = one if observation else zero
            path = tuple(observations)
            total, pos = leaves.get(path, (0, 0))
            leaves[path] = total + mass, pos + mass * world.y
        return cost + sum(pos * (1 - pos / total) for total, pos in leaves.values())

    assert Reference(law).decision((), budget, 8).best[0] == min(
        evaluate(tree) for tree in trees(set(prices), budget)
    )
