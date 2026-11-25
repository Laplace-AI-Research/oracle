"""Offline renderer and sampler. One UTF-8 byte is one fake token."""

from dataclasses import asdict, dataclass
import json
from typing import Callable

from .protocol import Observation


@dataclass(frozen=True)
class Reply:
    final: str
    deliberation: str = ""


@dataclass(frozen=True)
class Receipt:
    final: bytes
    output_ids: tuple[int, ...]
    input_tokens: int
    truncated: bool


def render(view: Observation) -> bytes:
    return json.dumps(asdict(view), sort_keys=True, separators=(",", ":")).encode()


def sample(view: Observation, policy: Callable[[Observation], Reply], *,
           max_tokens: int, context_limit: int) -> Receipt:
    input_tokens = len(render(view))
    if max_tokens <= 0 or input_tokens + max_tokens > context_limit:
        raise ValueError("generation does not fit the available context or token budget")
    reply = policy(view)
    # A synthetic newline separates nonempty deliberation from the final channel.
    prefix = (reply.deliberation + "\n").encode() if reply.deliberation else b""
    raw = prefix + reply.final.encode()
    returned = raw[:max_tokens]
    return Receipt(returned[len(prefix):], tuple(returned), input_tokens,
                   len(raw) > max_tokens)
