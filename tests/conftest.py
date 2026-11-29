from datetime import date

import pytest

from claimcheck.config import DEFAULT_DATA_DIR
from claimcheck.domain.policy_service import PolicyService
from claimcheck.domain.rules_engine import RulesEngine

# The use cases are written as if today were 6 Dec 2026 (see data/README.md).
TODAY = date(2026, 12, 6)


@pytest.fixture(scope="session")
def engine() -> RulesEngine:
    return RulesEngine.from_dir(DEFAULT_DATA_DIR)


@pytest.fixture(scope="session")
def policies() -> PolicyService:
    return PolicyService.from_dir(DEFAULT_DATA_DIR)


@pytest.fixture
def today() -> date:
    return TODAY
