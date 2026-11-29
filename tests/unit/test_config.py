from datetime import date

import pytest

from claimcheck.config import DEFAULT_DATA_DIR, Settings


def test_defaults_work_without_any_env(monkeypatch):
    for name in ("CLAIMCHECK_BACKEND", "RETRIEVER_MODE", "CLAIMCHECK_TODAY", "CLAIMCHECK_DB_PATH"):
        monkeypatch.delenv(name, raising=False)
    s = Settings.from_env()
    assert s.backend in ("rules", "hf", "openai_compat")
    assert s.data_dir == DEFAULT_DATA_DIR


def test_today_can_be_frozen(monkeypatch):
    monkeypatch.setenv("CLAIMCHECK_TODAY", "2026-12-06")
    assert Settings.from_env().today() == date(2026, 12, 6)


def test_relative_paths_resolve_against_repo_root(monkeypatch):
    monkeypatch.setenv("CLAIMCHECK_DB_PATH", "var/test.db")
    assert Settings.from_env().db_path.is_absolute()


@pytest.mark.parametrize("field,value", [("backend", "gpt"), ("retriever_mode", "faiss")])
def test_invalid_choices_are_rejected(field, value):
    with pytest.raises(ValueError):
        Settings(**{field: value})
