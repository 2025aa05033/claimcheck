"""D4 evidence: replays every scenario in tests/scenarios (S1-S5, use cases) and tests/negative
(N1-N4) through the real ConversationManager and checks expected against actual.

Runs on the rules backend by default (no GPU). To replay with an LLM:
    CLAIMCHECK_SCENARIO_BACKEND=hf pytest tests/test_scenarios.py
For a readable expected-vs-actual report and transcripts: python scripts/run_scenarios.py
"""

import os
from pathlib import Path

import pytest

from claimcheck.config import DEFAULT_DATA_DIR, Settings
from claimcheck.dialogue.services import Domain
from claimcheck.nlu.parser import build_nlu
from claimcheck.scenarios import load_scenarios, run_scenario

HERE = Path(__file__).parent
SCENARIOS = load_scenarios(HERE / "scenarios", HERE / "negative")
BACKEND = os.getenv("CLAIMCHECK_SCENARIO_BACKEND", "rules")


@pytest.fixture(scope="module")
def domain():
    return Domain.from_dir(
        DEFAULT_DATA_DIR, retriever_mode=os.getenv("CLAIMCHECK_SCENARIO_RETRIEVER", "bm25")
    )


@pytest.fixture(scope="module")
def nlu(domain):
    nlu = build_nlu(Settings(**{**Settings.from_env().__dict__, "backend": BACKEND}), domain.engine)
    assert BACKEND == "rules" or nlu.backend is not None, nlu.startup_error
    return nlu


def test_there_are_enough_scenarios():
    use_cases = {s["use_case"] for s in SCENARIOS if s.get("use_case")}
    negatives = [s for s in SCENARIOS if s.get("negative")]
    assert use_cases == {"UC1", "UC2", "UC3", "UC4", "UC5"}
    assert len({s["id"][:2] for s in negatives}) == 4  # N1-N4
    assert len(SCENARIOS) >= 7  # the brief's minimum, with at least 2 negative


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_scenario(scenario, domain, nlu):
    result = run_scenario(scenario, domain, nlu)
    assert result.error is None, result.error
    failures = "\n".join(
        f"  {c.where}: {c.name}: expected {c.expected!r}, got {c.actual!r}" for c in result.failures
    )
    assert result.passed, f"{scenario['id']} failed:\n{failures}"
