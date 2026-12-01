"""Qwen (or any chat model) in-process with Hugging Face transformers.

The primary backend on the Prayogshala GPU: Qwen/Qwen2.5-3B-Instruct in bfloat16, greedy
decoding, max 256 new tokens, and generation stopped at the per-turn time budget. Runs on CPU
too (in float32), which is slow for 3B but fine for a 0.5B smoke test.
"""

from __future__ import annotations

import logging
import time

from claimcheck.nlu.backends.base import BackendError, BackendTimeout, LLMResponse

log = logging.getLogger(__name__)


class HFBackend:
    name = "hf"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        revision: str = "main",
        dtype: str = "bfloat16",
        max_new_tokens: int = 256,
        device: str | None = None,
    ):
        import torch  # optional dependency (requirements-ml.txt)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model = model_id
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Half precision is fast on GPU; on CPU it is slow or unsupported, so use float32 there.
        torch_dtype = getattr(torch, dtype) if self.device == "cuda" else torch.float32
        self.dtype = str(torch_dtype).replace("torch.", "")
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self._model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch_dtype)
        self._model.to(self.device).eval()
        log.info(
            "loaded %s@%s on %s (%s) in %.1fs",
            model_id,
            revision,
            self.device,
            self.dtype,
            time.perf_counter() - t0,
        )

    def complete_json(self, messages: list[dict[str, str]], schema: dict, timeout: float) -> LLMResponse:
        torch = self._torch
        try:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            n_in = int(inputs["input_ids"].shape[1])
            t0 = time.perf_counter()
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,  # greedy: the same input always gives the same output
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    max_time=timeout,  # stop generating when the turn's time budget is spent
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            elapsed = time.perf_counter() - t0
        except Exception as exc:  # CUDA OOM, tokenizer errors, ...
            raise BackendError(f"{type(exc).__name__}: {exc}") from exc

        new_tokens = output[0][n_in:]
        finished = len(new_tokens) > 0 and int(new_tokens[-1]) == self.tokenizer.eos_token_id
        if elapsed >= timeout and not finished:
            raise BackendTimeout(f"generation stopped at the {timeout:.0f}s budget")
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return LLMResponse(
            text=text, latency_ms=round(elapsed * 1000, 1), tokens_in=n_in, tokens_out=int(len(new_tokens))
        )
