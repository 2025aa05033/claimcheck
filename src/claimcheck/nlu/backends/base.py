"""What an LLM backend must provide, the errors it may raise, and JSON extraction helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol


class BackendError(Exception):
    """The backend could not produce an answer (connection refused, model error, ...)."""


class BackendTimeout(BackendError):
    """The backend did not answer within the per-turn time budget."""


class InvalidJSON(ValueError):
    """The model answered, but not with a single parseable JSON object."""


@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    tokens_in: int | None = None
    tokens_out: int | None = None


class LLMBackend(Protocol):
    name: str  # "hf" | "openai_compat" | a test double
    model: str  # model id recorded in every trace

    def complete_json(self, messages: list[dict[str, str]], schema: dict, timeout: float) -> LLMResponse:
        """Send chat messages; return the raw text of a reply that should be one JSON object.

        Raises BackendTimeout or BackendError. Does not parse the JSON: NLU does that, so that
        parsing, validation and retry behave identically for every backend.
        """
        ...


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first complete JSON object out of a model reply. Small models sometimes wrap it
    in a code fence or add a sentence before or after it; both are tolerated."""
    if not text or not text.strip():
        raise InvalidJSON("empty reply")
    fenced = _FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    if start < 0:
        raise InvalidJSON("no JSON object in reply")
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(candidate)):
        ch = candidate[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(candidate[start : i + 1])
                except json.JSONDecodeError as exc:
                    raise InvalidJSON(f"malformed JSON: {exc.msg}") from exc
                if not isinstance(obj, dict):
                    raise InvalidJSON("JSON is not an object")
                return obj
    raise InvalidJSON("unterminated JSON object (reply cut off?)")
