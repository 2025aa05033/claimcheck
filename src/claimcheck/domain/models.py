"""Domain data types shared by the policy service, rules engine, checklist and dialogue layer.

All of these are Pydantic models, so they validate on load and serialise cleanly into the
JSON task state that the dialogue layer stores in SQLite.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

Line = Literal["health", "motor", "travel"]


# --- Reference data -------------------------------------------------------------------------


class Member(BaseModel):
    name: str
    relation: str
    age: int


class Vehicle(BaseModel):
    type: str
    description: str
    registration: str


class Trip(BaseModel):
    destination: str
    start_date: date
    end_date: date

    def contains(self, d: date) -> bool:
        return self.start_date <= d <= self.end_date


class Policy(BaseModel):
    policy_number: str
    line: Line
    plan: str
    cover: str
    status: Literal["active", "expired", "cancelled"]
    start_date: date
    end_date: date
    cancelled_on: date | None = None
    sum_insured: int
    holder: str
    insured_members: list[Member] = Field(default_factory=list)
    vehicle: Vehicle | None = None
    trip: Trip | None = None

    def in_force_on(self, d: date) -> bool:
        """True if the policy covered events on date d (inside the period, before any cancellation)."""
        if self.cancelled_on is not None and d >= self.cancelled_on:
            return False
        return self.start_date <= d <= self.end_date

    def summary(self) -> dict:
        """The compact view of the policy kept in the dialogue task state."""
        out = {
            "policy_number": self.policy_number,
            "line": self.line,
            "plan": self.plan,
            "cover": self.cover,
            "status": self.status,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
        }
        if self.trip:
            out["trip"] = self.trip.model_dump(mode="json")
        if self.vehicle:
            out["vehicle"] = self.vehicle.registration
        return out


class Hospital(BaseModel):
    id: str
    name: str
    city: str
    network: bool
    aliases: list[str] = Field(default_factory=list)


# --- Results of rule evaluation -------------------------------------------------------------


class Reason(BaseModel):
    """Why a claim cannot proceed. Always names the clause it comes from (when there is one)."""

    code: str
    message: str
    clause: str | None = None
    alternatives: list[str] = Field(default_factory=list)  # claim types the user could pick instead
    suggest_handoff: bool = False


class Flag(BaseModel):
    """Something that doesn't block the claim but the user (or a human reviewer) must know."""

    code: str
    message: str
    clause: str | None = None


class Eligibility(BaseModel):
    ok: bool
    reasons: list[Reason] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    pending_checks: list[str] = Field(default_factory=list)  # checks waiting for a slot value


class ChecklistItem(BaseModel):
    doc_id: str
    label: str
    clause: str
    kind: Literal["document", "action"] = "document"
    stage: Literal["required", "optional", "final"] = "required"
    provided: bool = False
    reason: str | None = None  # why a conditional document was added


class Deadline(BaseModel):
    id: str
    label: str
    due: date
    clause: str
    passed: bool = False


class Checklist(BaseModel):
    policy_number: str
    claim_type: str
    title: str
    items: list[ChecklistItem]
    deadlines: list[Deadline] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)

    def item(self, doc_id: str) -> ChecklistItem | None:
        return next((i for i in self.items if i.doc_id == doc_id), None)
