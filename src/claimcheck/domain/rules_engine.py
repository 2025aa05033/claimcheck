"""Interprets data/rules.yaml: what to ask, whether a claim is eligible, and what documents it needs.

Everything here is deterministic and side-effect free. The LLM never reaches this code; it only
receives slot values that the dialogue layer has already validated. Every refusal, flag,
checklist item and deadline carries the policy-wording clause it comes from.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from claimcheck.domain.formatting import as_date, fmt_date
from claimcheck.domain.models import (
    Checklist,
    ChecklistItem,
    Deadline,
    Eligibility,
    Flag,
    Policy,
    Reason,
)
from claimcheck.domain.policy_service import HospitalDirectory

# --- Schema of rules.yaml (validated on load, so a broken file fails fast) -------------------


class _Model(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class SlotSpec(_Model):
    type: str
    ask: str
    hint: str | None = None
    allow_future: bool = True
    values: list[str] | None = None


class DocumentSpec(_Model):
    label: str
    short: str = ""  # name used in running text; defaults to the label
    kind: str = "document"
    clause: str | None = None
    aliases: list[str] = Field(default_factory=list)


class CoverSpec(_Model):
    label: str
    clause: str


class LineSpec(_Model):
    label: str
    prefix: str


class CheckRule(_Model):
    type: str
    clause: str
    date_slot: str | None = None
    slot: str | None = None
    days: int | None = None
    values: list[str] | None = None
    alternative: str | None = None


class ConditionalDocs(_Model):
    if_: dict[str, Any] = Field(alias="if")
    add: list[str]
    because: str = ""  # shown to the user: "Because the claim is over ₹1,00,000, you'll also need ..."


class DocumentRules(_Model):
    clause: str
    always: list[str]
    when: list[ConditionalDocs] = Field(default_factory=list)
    optional: list[str] = Field(default_factory=list)
    final_stage: list[str] = Field(default_factory=list)


class DeadlineRule(_Model):
    id: str
    label: str
    from_: str = Field(alias="from")
    days: int
    clause: str
    if_: dict[str, Any] | None = Field(default=None, alias="if")


class IntimationRule(_Model):
    hours: int
    from_: str = Field(alias="from")
    clause: str


class ClaimTypeRule(_Model):
    line: str
    label: str
    describe: str = ""  # one line telling the LLM when this claim type applies
    clause: str
    requires_cover: list[str]
    ask_for: list[str]
    checks: list[CheckRule] = Field(default_factory=list)
    intimation: IntimationRule | None = None
    documents: DocumentRules
    deadlines: list[DeadlineRule] = Field(default_factory=list)


class RulesFile(_Model):
    meta: dict[str, Any]
    lines: dict[str, LineSpec]
    covers: dict[str, CoverSpec]
    slots: dict[str, SlotSpec]
    documents: dict[str, DocumentSpec]
    claim_types: dict[str, ClaimTypeRule]


# --- Conditions -----------------------------------------------------------------------------

_OPS = {
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
    "in": lambda a, b: a in b,
}


def condition_holds(cond: dict[str, Any] | None, slots: dict[str, Any]) -> bool:
    """True if every clause of the condition holds. An unknown slot value never satisfies it."""
    if not cond:
        return True
    for slot, expected in cond.items():
        if slot not in slots or slots[slot] is None:
            return False
        actual = slots[slot]
        if isinstance(expected, dict):
            for op, operand in expected.items():
                try:
                    if not _OPS[op](actual, operand):
                        return False
                except TypeError:
                    return False
        elif actual != expected:
            return False
    return True


# --- Engine ---------------------------------------------------------------------------------


class RulesEngine:
    def __init__(self, rules: RulesFile, hospitals: HospitalDirectory):
        self.rules = rules
        self.hospitals = hospitals

    @classmethod
    def from_dir(cls, data_dir: Path) -> RulesEngine:
        raw = yaml.safe_load((data_dir / "rules.yaml").read_text(encoding="utf-8"))
        return cls(RulesFile.model_validate(raw), HospitalDirectory.from_dir(data_dir))

    # Lookups ---------------------------------------------------------------------------------

    def claim_type(self, claim_type: str) -> ClaimTypeRule:
        try:
            return self.rules.claim_types[claim_type]
        except KeyError:
            raise KeyError(f"unknown claim type {claim_type!r}") from None

    def claim_type_ids(self, line: str | None = None) -> list[str]:
        return [k for k, v in self.rules.claim_types.items() if line is None or v.line == line]

    def claim_type_label(self, claim_type: str) -> str:
        return self.claim_type(claim_type).label

    def document_ids(self) -> list[str]:
        return list(self.rules.documents)

    def doc_short(self, doc_id: str) -> str:
        """The name of a document for running text ("PIR", "boarding pass")."""
        spec = self.rules.documents[doc_id]
        return spec.short or spec.label

    def slot_spec(self, slot: str) -> SlotSpec:
        return self.rules.slots[slot]

    def covered_claim_types(self, policy: Policy) -> list[str]:
        """Claim types this policy's cover allows (offered to the user when they haven't said)."""
        return [
            ct_id
            for ct_id, ct in self.rules.claim_types.items()
            if ct.line == policy.line and policy.cover in ct.requires_cover
        ]

    def required_slots(self, claim_type: str) -> list[str]:
        return list(self.claim_type(claim_type).ask_for)

    def missing_slots(self, claim_type: str, slots: dict[str, Any]) -> list[str]:
        return [s for s in self.required_slots(claim_type) if slots.get(s) is None]

    # Slot validation -------------------------------------------------------------------------

    def validate_slot(self, slot: str, value: Any, today: date) -> str | None:
        """Return None if the value is acceptable, else a message explaining why not."""
        spec = self.rules.slots.get(slot)
        if spec is None:
            return f"Unknown detail {slot!r}."
        hint = spec.hint or ""
        if spec.type == "date":
            try:
                d = as_date(value)
            except (TypeError, ValueError):
                return hint or "Please give a valid date."
            if not spec.allow_future and d > today:
                return f"{fmt_date(d)} is in the future. {hint}".strip()
        elif spec.type == "amount":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                return hint or "Please give a positive amount."
        elif spec.type == "bool":
            if not isinstance(value, bool):
                return hint or "Please answer yes or no."
        elif spec.type == "enum":
            if value not in (spec.values or []):
                return f"Please choose one of: {', '.join(v.replace('_', ' ') for v in spec.values or [])}."
        elif spec.type == "claim_type":
            if value not in self.rules.claim_types:
                return "I don't recognise that claim type."
        elif spec.type in ("hospital", "policy_number") and (not isinstance(value, str) or not value.strip()):
            return hint or "Please give a name."
        return None

    # Eligibility -----------------------------------------------------------------------------

    def check_coverage(self, policy: Policy, claim_type: str) -> Reason | None:
        """Is this claim type possible at all under this policy's line and cover?"""
        ct = self.claim_type(claim_type)
        line_label = self.rules.lines[policy.line].label
        if ct.line != policy.line:
            return Reason(
                code="wrong_line",
                message=(
                    f"{policy.policy_number} is a {line_label} policy, so it can't be used for a "
                    f"{self.rules.lines[ct.line].label.lower()} claim ({ct.label.lower()})."
                ),
                alternatives=self.covered_claim_types(policy),
            )
        if policy.cover not in ct.requires_cover:
            cover = self.rules.covers[f"{policy.line}.{policy.cover}"]
            return Reason(
                code="not_covered",
                message=f"This policy has {cover.label.lower()}, which doesn't cover {ct.label.lower()}.",
                clause=cover.clause,
                alternatives=self.covered_claim_types(policy),
                suggest_handoff=True,
            )
        return None

    def check_eligibility(
        self, policy: Policy, claim_type: str, slots: dict[str, Any], today: date
    ) -> Eligibility:
        """Run every check whose inputs are known. Checks still waiting for a slot are listed as pending."""
        not_covered = self.check_coverage(policy, claim_type)
        if not_covered:
            return Eligibility(ok=False, reasons=[not_covered])

        ct = self.claim_type(claim_type)
        reasons: list[Reason] = []
        pending: list[str] = []
        for check in ct.checks:
            slot = check.date_slot or check.slot
            if slots.get(slot) is None:
                pending.append(check.type)
                continue
            reason = self._run_check(check, policy, slots[slot])
            if reason:
                reasons.append(reason)
        return Eligibility(
            ok=not reasons,
            reasons=reasons,
            flags=self._intimation_flags(ct, slots, today),
            pending_checks=pending,
        )

    def _run_check(self, check: CheckRule, policy: Policy, value: Any) -> Reason | None:
        if check.type == "policy_active":
            d = as_date(value)
            if policy.in_force_on(d):
                return None
            if policy.cancelled_on and d >= policy.cancelled_on:
                why = f"was cancelled on {fmt_date(policy.cancelled_on)}"
            elif d > policy.end_date:
                why = f"ended on {fmt_date(policy.end_date)}"
            else:
                why = f"only started on {fmt_date(policy.start_date)}"
            return Reason(
                code="policy_inactive",
                message=f"Policy {policy.policy_number} {why}, so it doesn't cover {fmt_date(d)}.",
                clause=check.clause,
                suggest_handoff=True,
            )

        if check.type == "waiting_period":
            d = as_date(value)
            ends = policy.start_date + timedelta(days=check.days or 0)
            if d >= ends:
                return None
            return Reason(
                code="waiting_period",
                message=(
                    f"Your policy started on {fmt_date(policy.start_date)}. Illness in the first "
                    f"{check.days} days (until {fmt_date(ends - timedelta(days=1))}) isn't covered, "
                    "unless it was caused by an accident; a human advisor can review accident cases."
                ),
                clause=check.clause,
                suggest_handoff=True,
            )

        if check.type == "network_hospital":
            hospital = self.hospitals.find(str(value))
            if hospital and hospital.network:
                return None
            name = hospital.name if hospital else str(value)
            return Reason(
                code="non_network",
                message=f"{name} isn't in our network, so cashless treatment isn't possible there.",
                clause=check.clause,
                alternatives=[check.alternative] if check.alternative else [],
            )

        if check.type in ("within_trip", "before_trip"):
            d = as_date(value)
            trip = policy.trip
            if trip is None:
                return Reason(code="no_trip", message="This policy has no trip dates.", clause=check.clause)
            span = f"{fmt_date(trip.start_date)} to {fmt_date(trip.end_date)}"
            if check.type == "within_trip" and not trip.contains(d):
                return Reason(
                    code="outside_trip",
                    message=f"{fmt_date(d)} is outside your insured trip ({span}).",
                    clause=check.clause,
                    suggest_handoff=True,
                )
            if check.type == "before_trip" and d >= trip.start_date:
                return Reason(
                    code="not_before_trip",
                    message=(
                        f"Cancellation cover only applies before departure ({fmt_date(trip.start_date)}); "
                        f"{fmt_date(d)} is not before it."
                    ),
                    clause=check.clause,
                    suggest_handoff=True,
                )
            return None

        if check.type == "slot_in":
            if value in (check.values or []):
                return None
            allowed = ", ".join(v.replace("_", " ") for v in check.values or [])
            return Reason(
                code="reason_not_covered",
                message=f"Only these reasons are covered: {allowed}.",
                clause=check.clause,
                suggest_handoff=True,
            )

        raise ValueError(f"unknown check type {check.type!r} in rules.yaml")

    @staticmethod
    def _intimation_flags(ct: ClaimTypeRule, slots: dict[str, Any], today: date) -> list[Flag]:
        rule = ct.intimation
        if rule is None or slots.get(rule.from_) is None:
            return []
        elapsed_days = (today - as_date(slots[rule.from_])).days
        if elapsed_days * 24 <= rule.hours:
            return []
        return [
            Flag(
                code="late_intimation",
                message=(
                    f"This is being reported more than {rule.hours} hours after the event, so a claims "
                    "officer will review the delay. You can still go ahead with the documents."
                ),
                clause=rule.clause,
            )
        ]

    # Checklist -------------------------------------------------------------------------------

    def build_checklist(
        self, policy: Policy, claim_type: str, slots: dict[str, Any], today: date
    ) -> Checklist:
        """The personalised document checklist. Call only once every ask_for slot is known."""
        missing = self.missing_slots(claim_type, slots)
        if missing:
            raise ValueError(f"cannot build a checklist yet; missing {missing}")
        ct = self.claim_type(claim_type)
        docs = ct.documents

        required = list(docs.always)
        reasons: dict[str, str] = {}
        for rule in docs.when:
            if condition_holds(rule.if_, slots):
                required += rule.add
                for doc_id in rule.add:
                    reasons.setdefault(doc_id, rule.because)

        items: list[ChecklistItem] = []
        seen: set[str] = set()

        def add(doc_id: str, stage: str) -> None:
            if doc_id in seen:
                return
            seen.add(doc_id)
            spec = self.rules.documents[doc_id]
            items.append(
                ChecklistItem(
                    doc_id=doc_id,
                    label=spec.label,
                    clause=spec.clause or docs.clause,
                    kind=spec.kind,
                    stage=stage,
                    reason=reasons.get(doc_id) or None,
                )
            )

        # Blocking actions first, then documents, then optional and final-stage items.
        for doc_id in sorted(required, key=lambda d: self.rules.documents[d].kind != "action"):
            add(doc_id, "required")
        for doc_id in docs.optional:
            add(doc_id, "optional")
        for doc_id in docs.final_stage:
            add(doc_id, "final")

        deadlines = []
        for rule in ct.deadlines:
            if not condition_holds(rule.if_, slots):
                continue
            due = as_date(slots[rule.from_]) + timedelta(days=rule.days)
            deadlines.append(
                Deadline(id=rule.id, label=rule.label, due=due, clause=rule.clause, passed=due < today)
            )

        flags = self._intimation_flags(ct, slots, today)
        for dl in deadlines:
            if dl.passed:
                flags.append(
                    Flag(
                        code=f"{dl.id}_deadline_passed",
                        message=f"The deadline ({dl.label.lower()} {fmt_date(dl.due)}) has passed; "
                        "a claims officer will need to review the delay.",
                        clause=dl.clause,
                    )
                )

        line_label = self.rules.lines[ct.line].label
        return Checklist(
            policy_number=policy.policy_number,
            claim_type=claim_type,
            title=f"{line_label} · {ct.label} · {policy.policy_number}",
            items=items,
            deadlines=deadlines,
            flags=flags,
        )
