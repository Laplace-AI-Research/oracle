"""Read-only public interface and untrusted final-channel action parser."""

from dataclasses import dataclass
import json
import re


@dataclass(frozen=True)
class Source:
    id: str
    price: int


@dataclass(frozen=True)
class Purchase:
    source: str
    p: str
    reading: int
    price_paid: int
    remaining_credits: int


@dataclass(frozen=True)
class Observation:
    schema: str
    question: str
    prior: float
    law: str
    sources: tuple[Source, ...]
    remaining_credits: int
    remaining_tokens: int
    remaining_purchases: int
    history: tuple[Purchase, ...]


@dataclass(frozen=True)
class Query:
    p: int  # integer thousandths
    source: str


@dataclass(frozen=True)
class Stop:
    p: int


class InvalidAction(ValueError):
    pass


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise InvalidAction("duplicate field")
    return result


def parse(final: bytes) -> Query | Stop:
    try:
        data = json.loads(final.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise InvalidAction("invalid JSON object") from exc
    if type(data) is not dict:
        raise InvalidAction("expected one object")
    p = data.get("p")
    if not isinstance(p, str) or not re.fullmatch(r"(?:0\.[0-9]{3}|1\.000)", p):
        raise InvalidAction("invalid probability")
    thousandths = int(p.replace(".", ""))
    if data.keys() == {"action", "p"} and data["action"] == "stop":
        return Stop(thousandths)
    if data.keys() == {"action", "source", "p"} and data["action"] == "query":
        if isinstance(data["source"], str):
            return Query(thousandths, data["source"])
    raise InvalidAction("invalid action schema")
