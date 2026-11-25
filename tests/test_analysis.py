import pytest

np = pytest.importorskip("numpy")
from laplace_oracle.analysis import paired, summary


def test_paired_averages_equal_families_and_keeps_world_clusters():
    arms = {}
    for s in (1, 2):
        rows = [
            {"family": f, "uid": i, "budget": b, "reward": 0, "y": 0}
            for f, n in [("large", 10), ("small", 1)]
            for i in range(n)
            for b in (0, 2, 4, 8)
        ]
        arms[f"sft-{s}"] = rows
        arms[f"rl-{s}"] = [
            {**r, "reward": 2 if r["family"] == "small" else 0} for r in rows
        ]
    result = paired(arms, seeds=(1, 2))
    assert result["delta"] == 1 and result["ci_world"] == [1, 1]
    arms["rl-2"].pop()
    with pytest.raises(ValueError, match="coverage"):
        paired(arms, seeds=(1, 2))


def test_invalid_attempt_stays_in_scores():
    valid = dict(p=1000, y=1, brier=0, reward=0, spend=0, budget=2, purchases=0)
    stats = summary([valid, {**valid, "p": None, "brier": 1, "reward": -2.1}])
    assert stats["valid_rate"] == stats["brier"] == 0.5
    assert stats["valid_brier"] == 0 and stats["logloss"] > 6


def test_integrated_reward_averages_over_the_unseen_target_only():
    from laplace_oracle.analysis import conditional_reward

    base = dict(p=800, turns=[{"q": 0.8}])
    good = {**base, "reward": -0.065, "brier": 0.04}
    bad = {**base, "reward": -0.665, "brier": 0.64}
    assert conditional_reward(good) == pytest.approx(-0.185)
    assert conditional_reward(bad) == pytest.approx(
        0.8 * good["reward"] + 0.2 * bad["reward"]
    )
    assert conditional_reward({"p": None, "reward": -2.1}) == -2.1


def test_replay_requires_registered_worlds_even_if_all_arms_omit_one():
    pytest.importorskip("tokenizers")
    from types import SimpleNamespace
    from laplace_oracle.replay import check_panel

    cases = [SimpleNamespace(family="shared", uid=i) for i in range(4)]
    rows = [
        dict(uid=i, family="shared", budget=b, arm="model")
        for i in (0, 1)
        for b in (0, 2, 4, 8)
    ]
    check_panel(rows, cases, {"shared": 2}, "model")
    with pytest.raises(ValueError, match="coverage"):
        check_panel(rows[:-1], cases, {"shared": 2}, "model")
    with pytest.raises(ValueError, match="coverage"):
        check_panel([*rows[:-1], rows[0]], cases, {"shared": 2}, "model")
    with pytest.raises(ValueError, match="coverage"):
        check_panel(
            [{**x, "uid": 3} if x["uid"] == 1 else x for x in rows],
            cases,
            {"shared": 2},
            "model",
        )
