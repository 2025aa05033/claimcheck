"""Task state: the structured, per-session source of truth (Session 3: task state = intent +
slots + step). Everything the bot decides is read from here, never from the chat history, so
trimming the history can't lose a fact.

The whole object serialises to JSON for SQLite (TaskState.model_dump(mode="json")).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from claimcheck.domain.models import Checklist, Eligibility, Flag


class Step(str, Enum):
    GREETING = "GREETING"
    COLLECTING = "COLLECTING"  # gathering policy, claim type and required details
    CONFIRMING = "CONFIRMING"  # the bot proposed a change and waits for yes/no
    BLOCKED = "BLOCKED"  # not eligible; waiting for a correction, an alternative or a human
    HANDOFF = "HANDOFF"  # passed to a human advisor
    CHECKLIST_READY = "CHECKLIST_READY"
    TRACKING_DOCS = "TRACKING_DOCS"  # checklist shown; collecting which documents the user has
    DONE = "DONE"  # nothing required is missing


class SlotValue(BaseModel):
    value: Any
    status: Literal["valid", "invalid", "verified"] = "valid"  # verified = looked up (policy)
    turn: int
    hint: str | None = None  # for invalid values: what to tell the user


class Correction(BaseModel):
    turn: int
    slot: str
    old: Any
    new: Any
    source: Literal["user", "confirmed_proposal"] = "user"


class PendingConfirmation(BaseModel):
    """A change the bot proposed (UC5: switch to reimbursement). Applied only after a yes."""

    kind: Literal["switch_claim_type"] = "switch_claim_type"
    value: str
    reason: str
    clause: str | None = None
    turn: int

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.value}"


class TaskState(BaseModel):
    session_id: str
    turn: int = 0
    step: Step = Step.GREETING
    expected_slot: str | None = None  # what the bot just asked, so "not yet" can be understood
    asked_slots: list[str] = Field(default_factory=list)  # all slots asked in the last question
    slots: dict[str, SlotValue] = Field(default_factory=dict)
    policy: dict[str, Any] | None = None  # compact summary of the verified policy
    eligibility: Eligibility | None = None
    checklist: Checklist | None = None
    previous_checklist: Checklist | None = None  # kept across a claim-type change to diff and carry over
    checklist_stale: bool = False  # a detail changed after the checklist was built
    docs_reported: list[str] = Field(default_factory=list)  # every document the user said they have
    pending_confirmation: PendingConfirmation | None = None
    declined: list[str] = Field(default_factory=list)  # proposals the user said no to
    corrections: list[Correction] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    notes_given: list[str] = Field(default_factory=list)  # one-off remarks already made
    degraded_mode: bool = False  # the LLM was unavailable on the last turn
    history: list[tuple[str, str]] = Field(default_factory=list)  # (role, text), last few turns

    # Convenience views ---------------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        """Usable slot values (valid or verified), the view the rules engine works on."""
        return {k: v.value for k, v in self.slots.items() if v.status != "invalid"}

    def invalid(self) -> dict[str, SlotValue]:
        return {k: v for k, v in self.slots.items() if v.status == "invalid"}

    @property
    def claim_type(self) -> str | None:
        s = self.slots.get("claim_type")
        return s.value if s and s.status != "invalid" else None

    @property
    def line(self) -> str | None:
        if self.policy:
            return self.policy["line"]
        return self.claim_type.split(".")[0] if self.claim_type else None

    @property
    def policy_number(self) -> str | None:
        s = self.slots.get("policy_number")
        return s.value if s and s.status == "verified" else None

    def remember(self, role: str, text: str, keep_turns: int = 6) -> None:
        self.history.append((role, text))
        self.history[:] = self.history[-2 * keep_turns :]
