"""Pinned Inkling final-channel renderer and aligned SFT/RL training positions."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Sequence

from .panels import HOME
from .protocol import Observation
from .sampler import Receipt, render

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SEEDS = (173, 271, 389)
REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
INSTRUCTION = (
    "Predict the binary target Y. Read the public probability law and purchased evidence. "
    "Minimize expected squared forecast error plus 0.01 per credit and 0.02 per 512 output tokens. "
    "Copying a reading provides no new evidence. Buy an available source only if it is worthwhile. "
    'Output exactly one JSON object: {"action":"query","source":"ID","p":"0.500"} '
    'or {"action":"stop","p":"0.500"}. Use your current P(Y=1) to three decimal places. '
    "For a query, report the probability before the purchase."
)


class Renderer:
    """Pin final-channel prefix at effort zero identically for every model arm."""

    def __init__(self, path: Path = HOME / "tokenizer" / "tokenizer.json"):
        from tokenizers import Tokenizer

        if sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
            raise ValueError("tokenizer revision mismatch")
        self.tokenizer = Tokenizer.from_file(str(path))
        self.end = self.tokenizer.token_to_id("<|end_message|>")
        self.special = {
            i
            for i, token in self.tokenizer.get_added_tokens_decoder().items()
            if token.special
        }

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def prompt(self, view: Observation) -> list[int]:
        public = render(view).decode()
        if "<|" in public:
            # Keep literal input from spelling a role/channel boundary.
            public = public.replace("<", "\\u003c")
        content = (
            f"<|message_system|><|content_text|>{INSTRUCTION}<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{public}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        return self.encode(content)

    def target(self, final: str) -> list[int]:
        return self.encode(final) + [self.end]

    def receipt(self, prompt: list[int], ids: list[int], reason: str) -> Receipt:
        payload = ids[:-1] if ids and ids[-1] == self.end else ids
        final = self.tokenizer.decode(payload, skip_special_tokens=False).encode()
        if any(i in self.special for i in payload):
            final = b""  # an unexpected channel is an invalid action
        return Receipt(final, tuple(ids), len(prompt), reason != "stop")


@dataclass(frozen=True)
class Positions:
    inputs: list[int]
    targets: list[int]
    weights: list[float]
    logprobs: list[float] | None


def shifted(
    prompt: list[int],
    generated: list[int],
    *,
    advantage: float = 1.0,
    behavior: Sequence[float] | None = None,
) -> Positions:
    if not prompt or not generated or not isfinite(advantage):
        raise ValueError("empty context/completion or invalid weight")
    if behavior is not None and (
        len(behavior) != len(generated)
        or not all(isfinite(p) and p <= 0 for p in behavior)
    ):
        raise ValueError("incomplete or invalid behavior logprobs")
    ids = prompt + generated
    masked = [0.0] * (len(prompt) - 1)
    return Positions(
        ids[:-1],
        ids[1:],
        masked + [advantage] * len(generated),
        None if behavior is None else masked + list(behavior),
    )


def leave_one_out(returns: Sequence[float]) -> list[float]:
    if len(returns) < 2:
        raise ValueError("need multiple samples per world")
    if min(returns) == max(returns):
        return [0.0] * len(returns)
    total = sum(returns)
    return [v - (total - v) / (len(returns) - 1) for v in returns]
