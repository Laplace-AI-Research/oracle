"""Private terminal ledger. Penalty denominators are fixed across budgets."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Weights:
    evidence: Fraction = Fraction(8, 100)
    token: Fraction = Fraction(2, 100)

    def __post_init__(self) -> None:
        if min(self.evidence, self.token) < 0:
            raise ValueError("negative penalty weight")


@dataclass(frozen=True)
class Score:
    reason: str
    p_thousandths: int | None
    y: int
    credits_spent: int
    generated_tokens: int
    brier: Fraction
    evidence_penalty: Fraction
    token_penalty: Fraction
    reward: Fraction


def score(reason: str, p: int | None, y: int, credits: int, tokens: int,
          weights: Weights) -> Score:
    evidence = weights.evidence * Fraction(credits, 8)
    generation = weights.token * Fraction(tokens, 512)
    if p is None:
        brier = Fraction(1)
        reward = -2 - weights.evidence - weights.token
    else:
        brier = (Fraction(p, 1000) - y) ** 2
        reward = -brier - evidence - generation
    return Score(reason, p, y, credits, tokens, brier, evidence, generation, reward)
