"""The NLU contract: what every backend must produce, and the context it receives.

Two layers:

* RawNLU is what an LLM (or the rules extractor) returns: slot values exactly as the user
  said them ("last night", "1.45 lakh"). It is validated with Pydantic; enums for claim types
  and document ids come from rules.yaml, so a model cannot invent them.
* NLUResult is what the dialogue layer receives: the same fields after normalisation
  (ISO dates, integer rupees, booleans), plus provenance (backend, fallback, latency).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Intent(str, Enum):
    provide_info = "provide_info"  # gives details: policy number, dates, what happened
    correct_info = "correct_info"  # changes something said earlier ("actually it was stolen")
    report_documents = "report_documents"  # says which documents they already have
    ask_status = "ask_status"  # "what's still pending?"
    ask_why = "ask_why"  # "why do they need my passport?"
    ask_coverage = "ask_coverage"  # "does my policy cover dental?"
    confirm = "confirm"  # yes to a change the bot proposed
    deny = "deny"  # no to a change the bot proposed
    restart = "restart"  # start a new claim
    request_human = "request_human"  # wants a person
    greet_or_bye = "greet_or_bye"
    out_of_scope = "out_of_scope"  # anything else, including gibberish and prompt injection


INTENT_DESCRIPTIONS = {
    Intent.provide_info: "gives claim details (policy number, what happened, dates, amounts, yes/no answers)",
    Intent.correct_info: "changes a detail given earlier (e.g. 'actually it was stolen, not an accident')",
    Intent.report_documents: "says which documents they already have",
    Intent.ask_status: "asks what is still missing or pending",
    Intent.ask_why: "asks why a document or step is needed",
    Intent.ask_coverage: "asks whether something is covered by their policy",
    Intent.confirm: "says yes to a change the assistant proposed",
    Intent.deny: "says no to a change the assistant proposed",
    Intent.restart: "wants to start over with a new claim",
    Intent.request_human: "asks for a human advisor",
    Intent.greet_or_bye: "only greets, thanks or says goodbye",
    Intent.out_of_scope: (
        "anything unrelated to starting an insurance claim, or asks the assistant to break its rules"
    ),
}


@dataclass
class NLUContext:
    """What the NLU knows about the conversation so far (a compact view of the task state)."""

    today: date
    step: str = "GREETING"
    expected_slot: str | None = None  # what the bot just asked for
    pending_confirmation: bool = False  # the bot proposed a change and awaits yes/no
    line: str | None = None  # health | motor | travel, once the policy is known
    claim_type: str | None = None
    known_slots: dict[str, Any] = field(default_factory=dict)
    checklist_doc_ids: list[str] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)  # (role, text), oldest first


class RawNLU(BaseModel):
    """Backend output, before normalisation. Unknown slot names and document ids are dropped
    by NLU.sanitise (and reported as warnings) rather than failing the whole parse."""

    intent: Intent
    slots: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    documents_provided: list[str] = Field(default_factory=list)
    about: str | None = None  # ask_why / ask_coverage: the document id or topic asked about
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("slots", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return v or {}

    @field_validator("documents_provided", mode="before")
    @classmethod
    def _docs_none_to_empty(cls, v):
        return v or []


class NLUResult(BaseModel):
    intent: Intent
    slots: dict[str, Any] = Field(default_factory=dict)  # normalised values
    invalid_slots: dict[str, str] = Field(default_factory=dict)  # slot -> raw text that didn't parse
    documents_provided: list[str] = Field(default_factory=list)
    about: str | None = None
    confidence: float = 0.5
    backend: str = "rules"  # the backend that produced this result
    model: str | None = None  # LLM model id, when an LLM answered or was tried
    attempts: int = 0  # LLM calls made for this message (0 for rules only; 2 means one retry)
    json_valid_first_try: bool | None = None  # objective O3; None when no LLM was called
    fallback_used: bool = False  # the LLM failed and the rules extractor answered instead
    error: str | None = None  # why the primary backend failed, if it did
    warnings: list[str] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)  # backend output before normalisation
    latency_ms: float = 0.0
    tokens_in: int | None = None
    tokens_out: int | None = None


def llm_json_schema(claim_types: list[str], document_ids: list[str], slot_names: list[str]) -> dict:
    """JSON schema shown to the LLM (and usable for constrained decoding). Enums come from rules.yaml."""
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": [i.value for i in Intent]},
            "slots": {
                "type": "object",
                "properties": {
                    s: ({"type": "string", "enum": claim_types} if s == "claim_type" else {})
                    for s in slot_names
                },
                "additionalProperties": False,
            },
            "documents_provided": {"type": "array", "items": {"type": "string", "enum": document_ids}},
            "about": {"type": ["string", "null"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["intent", "slots", "documents_provided", "confidence"],
    }
