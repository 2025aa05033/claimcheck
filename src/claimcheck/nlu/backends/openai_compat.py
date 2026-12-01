"""Any OpenAI-compatible chat endpoint: Ollama on a laptop (qwen2.5:3b) or a hosted API.

One client covers every provider that speaks the OpenAI chat-completions protocol, so the team
can develop on laptops without a GPU and switch provider by editing .env only.
"""

from __future__ import annotations

import time

from claimcheck.nlu.backends.base import BackendError, BackendTimeout, LLMResponse


class OpenAICompatBackend:
    name = "openai_compat"

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        model: str = "qwen2.5:3b",
        max_tokens: int = 256,
        json_mode: bool = True,
    ):
        import openai

        self._openai = openai
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        # Retries are ours to control (one retry on bad JSON, then fall back), not the SDK's.
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=0)

    def complete_json(self, messages: list[dict[str, str]], schema: dict, timeout: float) -> LLMResponse:
        openai = self._openai
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "timeout": timeout,
        }
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except openai.APITimeoutError as exc:
            raise BackendTimeout(f"no reply within {timeout:.0f}s") from exc
        except openai.APIError as exc:  # connection refused, 4xx/5xx, unknown model, ...
            raise BackendError(f"{type(exc).__name__}: {exc}") from exc
        latency = round((time.perf_counter() - t0) * 1000, 1)
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=text,
            latency_ms=latency,
            tokens_in=getattr(usage, "prompt_tokens", None),
            tokens_out=getattr(usage, "completion_tokens", None),
        )
