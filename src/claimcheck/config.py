"""Runtime settings, read from environment variables (and an optional .env file).

Every setting has a default that works on a laptop with no GPU, so the app and the
tests run without any configuration. See .env.example for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"

BACKENDS = ("rules", "hf", "openai_compat")
RETRIEVER_MODES = ("hybrid", "bm25", "embedding")


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _repo_path(value: str) -> Path:
    """Resolve relative paths against the repo root, so the CWD doesn't matter."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


@dataclass(frozen=True)
class Settings:
    backend: str = "rules"
    hf_model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    hf_model_revision: str = "main"
    hf_dtype: str = "bfloat16"
    openai_base_url: str = "http://localhost:11434/v1"
    openai_api_key: str = "ollama"
    openai_model: str = "qwen2.5:3b"
    llm_timeout_s: float = 8.0
    llm_max_new_tokens: int = 256
    llm_history_turns: int = 6
    retriever_mode: str = "hybrid"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: Path = DEFAULT_DATA_DIR
    db_path: Path = field(default_factory=lambda: REPO_ROOT / "var" / "claimcheck.db")
    trace_path: Path = field(default_factory=lambda: REPO_ROOT / "var" / "traces.jsonl")
    log_level: str = "INFO"
    today_override: date | None = None

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"CLAIMCHECK_BACKEND must be one of {BACKENDS}, got {self.backend!r}")
        if self.retriever_mode not in RETRIEVER_MODES:
            raise ValueError(f"RETRIEVER_MODE must be one of {RETRIEVER_MODES}, got {self.retriever_mode!r}")

    def today(self) -> date:
        """The date the assistant treats as 'today' (frozen in tests via CLAIMCHECK_TODAY)."""
        return self.today_override or date.today()

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv(REPO_ROOT / ".env", override=False)
        today = _env("CLAIMCHECK_TODAY", "")
        return cls(
            backend=_env("CLAIMCHECK_BACKEND", cls.backend),
            hf_model_id=_env("HF_MODEL_ID", cls.hf_model_id),
            hf_model_revision=_env("HF_MODEL_REVISION", cls.hf_model_revision),
            hf_dtype=_env("HF_DTYPE", cls.hf_dtype),
            openai_base_url=_env("OPENAI_BASE_URL", cls.openai_base_url),
            openai_api_key=_env("OPENAI_API_KEY", cls.openai_api_key),
            openai_model=_env("OPENAI_MODEL", cls.openai_model),
            llm_timeout_s=float(_env("LLM_TIMEOUT_S", str(cls.llm_timeout_s))),
            llm_max_new_tokens=int(_env("LLM_MAX_NEW_TOKENS", str(cls.llm_max_new_tokens))),
            llm_history_turns=int(_env("LLM_HISTORY_TURNS", str(cls.llm_history_turns))),
            retriever_mode=_env("RETRIEVER_MODE", cls.retriever_mode),
            embedding_model=_env("EMBEDDING_MODEL", cls.embedding_model),
            data_dir=_repo_path(_env("CLAIMCHECK_DATA_DIR", str(DEFAULT_DATA_DIR))),
            db_path=_repo_path(_env("CLAIMCHECK_DB_PATH", "var/claimcheck.db")),
            trace_path=_repo_path(_env("CLAIMCHECK_TRACE_PATH", "var/traces.jsonl")),
            log_level=_env("CLAIMCHECK_LOG_LEVEL", cls.log_level).upper(),
            today_override=date.fromisoformat(today) if today else None,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Tests build their own Settings(...) instead of using this."""
    return Settings.from_env()
