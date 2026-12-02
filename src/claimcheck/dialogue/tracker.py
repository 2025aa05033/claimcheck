"""Dialogue state tracker: merges one NLU result into the task state.

Correction policy (design doc, section 05):
  * empty slot                      -> fill it
  * user gives a different value    -> apply now, log it in `corrections`, tell the user
  * bot proposed a change           -> stored as pending_confirmation; applied only on "yes"
  * invalid value                   -> slot marked invalid with a hint; the bot asks again
  * policy number changes           -> looked up again; eligibility re-checked
  * claim type changes              -> keep shared slots, drop slots the new type doesn't use,
                                       rebuild the checklist, carry over documents still needed

The tracker never decides what to say next; that is the orchestrator's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from claimcheck.dialogue.services import Domain
from claimcheck.dialogue.state import Correction, SlotValue, Step, TaskState
from claimcheck.domain import checklist as cl
from claimcheck.domain.formatting import fmt_date
from claimcheck.nlu.schema import Intent, NLUResult

KEEP_ACROSS_CLAIM_TYPES = {"policy_number", "claim_type"}


@dataclass
class TrackerResult:
    state: TaskState
    corrections: list[Correction] = field(default_factory=list)  # made this turn
    invalid: dict[str, str] = field(default_factory=dict)  # slot -> hint, this turn
    filled: list[str] = field(default_factory=list)  # slots newly filled or changed this turn
    policy_found: bool = False
    claim_type_changed: tuple[str | None, str] | None = None
    dropped_slots: list[str] = field(default_factory=list)
    marked: cl.MarkResult | None = None
    confirmed: bool | None = None  # answer to a pending confirmation, if one was given
    restarted: bool = False


def apply(state: TaskState, nlu: NLUResult, domain: Domain, today: date) -> TrackerResult:
    s = state.model_copy(deep=True)
    s.turn += 1
    result = TrackerResult(state=s)

    if nlu.intent == Intent.restart:
        fresh = TaskState(session_id=s.session_id, turn=s.turn, history=s.history)
        result.state, result.restarted = fresh, True
        return result

    if s.pending_confirmation is not None and nlu.intent in (Intent.confirm, Intent.deny):
        pending = s.pending_confirmation
        s.pending_confirmation = None
        if nlu.intent == Intent.confirm:
            result.confirmed = True
            _set_claim_type(s, pending.value, result, domain, source="confirmed_proposal")
        else:
            result.confirmed = False
            s.declined.append(pending.key)

    for name, value in nlu.slots.items():
        if name == "claim_type" and result.confirmed is not None:
            continue  # the yes/no answer already settled the claim type
        _merge(s, name, value, result, domain, today)

    ct = s.claim_type
    relevant = set(domain.engine.required_slots(ct)) | {"policy_number", s.expected_slot} if ct else None
    for name, raw in nlu.invalid_slots.items():
        if relevant is not None and name not in relevant:
            continue  # an unreadable value for a detail this claim doesn't use is not worth re-asking
        spec = domain.engine.rules.slots.get(name)
        hint = (spec.hint if spec else None) or "I couldn't understand that value."
        s.slots[name] = SlotValue(value=raw, status="invalid", turn=s.turn, hint=hint)
        result.invalid[name] = hint

    if nlu.documents_provided:
        new_docs = [d for d in nlu.documents_provided if d not in s.docs_reported]
        s.docs_reported += new_docs
        if s.checklist is not None:
            result.marked = cl.mark_provided(s.checklist, nlu.documents_provided)
            s.checklist = result.marked.checklist
    return result


# --- Slot merging ---------------------------------------------------------------------------


def _merge(s: TaskState, name: str, value: Any, result: TrackerResult, domain: Domain, today: date) -> None:
    if name == "policy_number":
        _set_policy(s, str(value), result, domain)
    elif name == "claim_type":
        _set_claim_type(s, str(value), result, domain, source="user")
    else:
        if domain.engine.slot_spec(name).type == "hospital":
            hospital = domain.engine.hospitals.find(str(value))
            value = hospital.name if hospital else str(value).strip()  # one spelling in the state
        error = domain.engine.validate_slot(name, value, today)
        if error:
            s.slots[name] = SlotValue(value=value, status="invalid", turn=s.turn, hint=error)
            result.invalid[name] = error
            return
        _store(s, name, value, result)
        ct = s.claim_type
        if s.checklist is not None and ct and name in domain.engine.required_slots(ct):
            s.checklist_stale = True


def _store(
    s: TaskState, name: str, value: Any, result: TrackerResult, status: str = "valid", source: str = "user"
):
    old = s.slots.get(name)
    if old is not None and old.status != "invalid" and old.value == value:
        if status == "verified" and old.status != "verified":
            old.status = "verified"
        return
    if old is not None and old.status != "invalid":
        correction = Correction(turn=s.turn, slot=name, old=old.value, new=value, source=source)
        s.corrections.append(correction)
        result.corrections.append(correction)
    s.slots[name] = SlotValue(value=value, status=status, turn=s.turn)
    result.filled.append(name)


def _set_policy(s: TaskState, number: str, result: TrackerResult, domain: Domain) -> None:
    policies = domain.policies
    spec = domain.engine.rules.slots["policy_number"]
    if not policies.validate_format(number):
        hint = f"I couldn't find that policy. {spec.hint}"
        s.slots["policy_number"] = SlotValue(value=number, status="invalid", turn=s.turn, hint=hint)
        result.invalid["policy_number"] = hint
        return
    policy = policies.lookup(number)
    if policy is None:
        hint = (
            f"I couldn't find policy {policies.normalise(number)}. "
            "Please check the number on your policy document."
        )
        s.slots["policy_number"] = SlotValue(value=number, status="invalid", turn=s.turn, hint=hint)
        result.invalid["policy_number"] = hint
        return
    previous_line = s.policy["line"] if s.policy else None
    before = s.policy_number
    _store(s, "policy_number", policy.policy_number, result, status="verified")
    if before != policy.policy_number:
        result.policy_found = True
        s.policy = policy.summary()
        s.eligibility = None
        if s.checklist is not None:
            s.checklist_stale = True
        if previous_line and previous_line != policy.line and s.claim_type:
            # A claim type from a different line can't apply to the new policy.
            result.dropped_slots.append("claim_type")
            del s.slots["claim_type"]


def _set_claim_type(s: TaskState, new: str, result: TrackerResult, domain: Domain, source: str) -> None:
    old = s.claim_type
    if old == new:
        return
    if new not in domain.engine.rules.claim_types:
        return  # NLU only emits known ids; this guards direct callers
    _store(s, "claim_type", new, result, source=source)
    result.claim_type_changed = (old, new)
    s.eligibility = None
    if old is not None:
        # Keep details the new claim type also uses; drop the old type's own (UC2: accident -> theft).
        keep = KEEP_ACROSS_CLAIM_TYPES | set(domain.engine.required_slots(new))
        old_only = set(domain.engine.required_slots(old)) - keep
        for slot in [k for k in s.slots if k in old_only]:
            result.dropped_slots.append(slot)
            del s.slots[slot]
    if s.checklist is not None:
        s.previous_checklist = s.checklist
        s.checklist = None
    s.checklist_stale = False
    if s.step in (Step.TRACKING_DOCS, Step.DONE, Step.BLOCKED, Step.CHECKLIST_READY):
        s.step = Step.COLLECTING


def describe_value(name: str, value: Any) -> str:
    """Human wording of a slot value, used when telling the user what changed."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if name.endswith("_date"):
        try:
            return fmt_date(value)
        except (TypeError, ValueError):
            return str(value)
    return str(value).replace("_", " ")
