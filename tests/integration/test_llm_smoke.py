"""Real-model smoke test, skipped unless CLAIMCHECK_LLM_SMOKE names a backend.

    CLAIMCHECK_LLM_SMOKE=hf pytest tests/integration -s          # Prayogshala GPU (Qwen 3B)
    CLAIMCHECK_LLM_SMOKE=openai_compat pytest tests/integration   # Ollama / hosted API

It checks the plumbing (load, generate, parse, validate) on a few use-case turns, not accuracy;
accuracy is measured by the NLU evaluation in eval/nlu.
"""

import os
from datetime import date

import pytest

from claimcheck.config import Settings
from claimcheck.nlu.parser import build_nlu
from claimcheck.nlu.schema import NLUContext

BACKEND = os.getenv("CLAIMCHECK_LLM_SMOKE", "")
pytestmark = pytest.mark.skipif(BACKEND not in ("hf", "openai_compat"), reason="set CLAIMCHECK_LLM_SMOKE")


@pytest.fixture(scope="module")
def nlu(engine):
    base = Settings.from_env()
    settings = Settings(**{**base.__dict__, "backend": BACKEND})
    nlu = build_nlu(settings, engine)
    assert nlu.backend is not None, nlu.startup_error
    return nlu


@pytest.mark.parametrize(
    "text,ctx,claim_type",
    [
        ("My bike was stolen. Policy MOT-2026-158.", NLUContext(date(2026, 12, 6)), "motor.theft"),
        (
            "Airline lost my bag on the way back from Bangkok on 10 Dec. TRV-2026-0077.",
            NLUContext(date(2026, 12, 16)),
            "travel.baggage",
        ),
    ],
)
def test_llm_backend_round_trip(nlu, text, ctx, claim_type):
    r = nlu.parse(text, ctx)
    print(r.model_dump(include={"intent", "slots", "attempts", "fallback_used", "latency_ms", "error"}))
    assert r.model and r.attempts >= 1
    if not r.fallback_used:
        assert r.slots.get("claim_type") == claim_type
