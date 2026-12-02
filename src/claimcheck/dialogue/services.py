"""The domain services the dialogue layer calls (Module 3), bundled so they can be built once
and passed around, and replaced in tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from claimcheck.domain.policy_service import DEFAULT_PATTERN, PolicyService
from claimcheck.domain.retriever import Retriever
from claimcheck.domain.rules_engine import RulesEngine


@dataclass
class Domain:
    engine: RulesEngine
    policies: PolicyService
    retriever: Retriever

    @classmethod
    def from_dir(
        cls, data_dir: Path, retriever_mode: str = "hybrid", embedding_model: str | None = None
    ) -> Domain:
        engine = RulesEngine.from_dir(data_dir)
        kwargs = {"embedding_model": embedding_model} if embedding_model else {}
        return cls(
            engine=engine,
            policies=PolicyService.from_dir(
                data_dir, engine.rules.meta.get("policy_number_pattern", DEFAULT_PATTERN)
            ),
            retriever=Retriever.from_dir(data_dir, mode=retriever_mode, **kwargs),
        )
