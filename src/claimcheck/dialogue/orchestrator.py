"""Workflow orchestrator: next_action(state) -> Action, by fixed priority rules.

This is the "workflow" pattern from Session 3: the steps are fixed, the LLM only fills slots,
and the code here decides every transition. It reads the domain services (policy lookup,
eligibility, checklist, retrieval) but changes nothing itself; the manager applies the
returned Action to the state. Same state in, same action out, so every path is testable.

Priority order for making progress on the claim:
  1. a confirmation is pending          -> ask for it
  2. a slot is invalid                  -> ask again with a hint
  3. no policy number                   -> ask for it
  4. no claim type                      -> ask, offering only the types this policy covers
  5. not covered / not eligible         -> explain with the clause; propose an alternative
                                           (needs a yes) or offer a human
  6. required details missing           -> ask for the next one (two yes/no questions at once)
  7. everything collected               -> build the checklist, carry over documents
  8. checklist exists                   -> track documents until nothing required is missing

Questions (why / coverage / status), out-of-scope messages and greetings can arrive at any
step: they are answered first and the progress action follows, so nothing is lost.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field

from claimcheck.dialogue.services import Domain
from claimcheck.dialogue.state import PendingConfirmation, Step, TaskState
from claimcheck.dialogue.tracker import TrackerResult
from claimcheck.domain import checklist as cl
from claimcheck.domain.models import Checklist, Eligibility, Reason
from claimcheck.nlu.schema import Intent, NLUResult

# Claim types where something went wrong for the user (they get a "sorry to hear that").
INCIDENT_TYPES = {
    "motor.own_damage",
    "motor.theft",
    "motor.third_party",
    "travel.baggage",
    "travel.medical",
    "travel.trip_cancellation",
}
BYE = re.compile(r"\b(bye|goodbye|thanks|thank you|thx|see you|that'?s all|done for now)\b", re.I)
# Progress actions that only report where things stand; they are not repeated after answering a question.
IDLE_KINDS = {"status"}
ASKING_KINDS = {"ask_slot", "ask_claim_type", "ask_confirmation", "propose_switch"}


class Answer(BaseModel):
    clause_id: str
    title: str
    line: str
    quote: str
    topic: str | None = None  # label of the document asked about


class Action(BaseModel):
    kind: str
    step: Step
    slots_to_ask: list[str] = Field(default_factory=list)
    hint: str | None = None
    options: list[str] = Field(default_factory=list)
    reasons: list[Reason] = Field(default_factory=list)
    eligibility: Eligibility | None = None
    checklist: Checklist | None = None
    diff: dict[str, list[str]] | None = None  # labels: added, removed, carried_over
    marked: dict[str, list[str]] | None = None  # labels: marked, already, not_needed
    pending: PendingConfirmation | None = None
    answer: Answer | None = None
    notes: list[str] = Field(default_factory=list)  # keys of one-off remarks (see responses)
    follow_up: Action | None = None

    def chain(self) -> list[Action]:
        return [self] + (self.follow_up.chain() if self.follow_up else [])


Action.model_rebuild()


def next_action(
    state: TaskState, nlu: NLUResult, events: TrackerResult, domain: Domain, today: date, text: str = ""
) -> Action:
    if events.restarted:
        return Action(kind="restart", step=Step.GREETING)
    if nlu.intent == Intent.request_human:
        return Action(kind="handoff", step=Step.HANDOFF)

    progress = _progress(state, nlu, events, domain, today)
    follow = None if progress.kind in IDLE_KINDS else progress

    if "input_guard:injection" in nlu.warnings:
        return Action(kind="refuse", step=progress.step, follow_up=_only_questions(progress))
    if nlu.intent == Intent.ask_why:
        return Action(
            kind="answer_why", step=progress.step, answer=_why(state, nlu, domain, text), follow_up=follow
        )
    if nlu.intent == Intent.ask_coverage:
        return Action(
            kind="answer_coverage",
            step=progress.step,
            answer=_coverage(state, domain, text),
            follow_up=follow,
        )
    if nlu.intent == Intent.ask_status:
        if state.checklist is None:
            return Action(kind="status", step=progress.step, follow_up=follow)
        return progress
    if nlu.intent == Intent.greet_or_bye:
        if BYE.search(text) and state.turn > 1:
            return Action(kind="goodbye", step=state.step)
        if not state.values():
            return Action(kind="greet", step=Step.GREETING)
        return progress
    if nlu.intent == Intent.out_of_scope and not events.filled and not events.invalid:
        return Action(kind="out_of_scope", step=progress.step, follow_up=_only_questions(progress))
    if events.confirmed is False and progress.kind == "blocked":
        # The user declined the proposed alternative: say what's left instead of re-proposing.
        progress.notes.append("declined")
    return progress


def _only_questions(progress: Action) -> Action | None:
    """After a refusal or an off-topic reply, repeat the open question (or the greeting)."""
    return progress if progress.kind in ASKING_KINDS or progress.kind == "greet" else None


# --- Progress ---------------------------------------------------------------------------------


def _progress(state: TaskState, nlu: NLUResult, ev: TrackerResult, domain: Domain, today: date) -> Action:
    engine = domain.engine
    values = state.values()
    notes = _notes(state, ev)

    # 1. A change the bot proposed is still waiting for a yes or no.
    if state.pending_confirmation is not None:
        return Action(
            kind="ask_confirmation", step=Step.CONFIRMING, pending=state.pending_confirmation, notes=notes
        )

    # 2. Something the user said couldn't be used.
    invalid = state.invalid()
    if invalid:
        name = "policy_number" if "policy_number" in invalid else next(iter(invalid))
        return Action(
            kind="ask_slot", step=Step.COLLECTING, slots_to_ask=[name], hint=invalid[name].hint, notes=notes
        )

    # 3. The policy.
    number = state.policy_number
    if number is None:
        if not values and nlu.intent in (Intent.greet_or_bye, Intent.out_of_scope):
            return Action(kind="greet", step=Step.GREETING)
        return Action(kind="ask_slot", step=Step.COLLECTING, slots_to_ask=["policy_number"], notes=notes)
    policy = domain.policies.lookup(number)

    # 4. The claim type.
    claim_type = state.claim_type
    if claim_type is None:
        return Action(
            kind="ask_claim_type",
            step=Step.COLLECTING,
            slots_to_ask=["claim_type"],
            options=engine.covered_claim_types(policy),
            notes=notes,
        )

    # 5. Coverage and eligibility (re-checked every turn; checks wait until their slot is known).
    eligibility = engine.check_eligibility(policy, claim_type, values, today)
    if not eligibility.ok:
        reason = eligibility.reasons[0]
        if reason.code == "non_network" and reason.alternatives:
            pending = PendingConfirmation(
                value=reason.alternatives[0], reason=reason.message, clause=reason.clause, turn=state.turn
            )
            if pending.key not in state.declined:
                return Action(
                    kind="propose_switch",
                    step=Step.CONFIRMING,
                    pending=pending,
                    reasons=[reason],
                    eligibility=eligibility,
                    notes=notes,
                )
        return Action(
            kind="blocked",
            step=Step.BLOCKED,
            reasons=eligibility.reasons,
            eligibility=eligibility,
            notes=notes,
        )
    notes += _passed_check_notes(state, claim_type, values, domain, eligibility)
    if ev.claim_type_changed and ev.claim_type_changed[0] is not None:
        notes.append("coverage_ok")

    # 6. Details the checklist depends on.
    missing = engine.missing_slots(claim_type, values)
    if missing:
        ask = missing[:1]
        if len(missing) > 1 and all(engine.slot_spec(s).type == "bool" for s in missing[:2]):
            ask = missing[:2]  # "Was anyone else involved, and is the car drivable?"
        return Action(
            kind="ask_slot", step=Step.COLLECTING, slots_to_ask=ask, eligibility=eligibility, notes=notes
        )

    # 7. Build (or rebuild) the checklist.
    if state.checklist is None or state.checklist_stale:
        new = engine.build_checklist(policy, claim_type, values, today)
        base = state.checklist or state.previous_checklist
        merged, diff = cl.carry_over(base, new)
        merged = cl.mark_provided(merged, state.docs_reported).checklist
        done = cl.is_complete(merged)
        return Action(
            kind="done" if done else "checklist_ready",
            step=Step.DONE if done else Step.TRACKING_DOCS,
            checklist=merged,
            diff={
                "added": [engine.doc_short(i.doc_id) for i in diff.added] if base else [],
                "removed": [engine.doc_short(i.doc_id) for i in diff.removed],
                "carried_over": [engine.doc_short(d) for d in diff.carried_over],
            },
            eligibility=eligibility,
            notes=notes,
        )

    # 8. Track documents.
    checklist = state.checklist
    if ev.marked is not None:
        done = cl.is_complete(checklist)
        return Action(
            kind="done" if done else "docs_update",
            step=Step.DONE if done else Step.TRACKING_DOCS,
            checklist=checklist,
            marked={
                "marked": [engine.doc_short(d) for d in ev.marked.marked],
                "already": [engine.doc_short(d) for d in ev.marked.already],
                "not_needed": [engine.doc_short(d) for d in ev.marked.not_needed],
            },
            notes=notes,
        )
    step = Step.DONE if cl.is_complete(checklist) else Step.TRACKING_DOCS
    return Action(kind="status", step=step, checklist=checklist, notes=notes)


def _notes(state: TaskState, ev: TrackerResult) -> list[str]:
    notes = []
    if ev.policy_found:
        notes.append("policy_found")
        if state.policy and state.policy["status"] != "active":
            notes.append("policy_status")
    first_claim_type = ev.claim_type_changed and ev.claim_type_changed[0] is None
    if first_claim_type and ev.claim_type_changed[1] in INCIDENT_TYPES and "empathy" not in state.notes_given:
        notes.append("empathy")
    return notes


def _passed_check_notes(
    state: TaskState, claim_type: str, values: dict, domain: Domain, eligibility
) -> list[str]:
    """Good news worth saying once: 'Sunrise is a network hospital', '10 Dec is within your trip'."""
    notes = []
    for check in domain.engine.claim_type(claim_type).checks:
        if check.type not in ("network_hospital", "within_trip") or check.type in eligibility.pending_checks:
            continue
        key = f"{check.type}:{values.get(check.date_slot or check.slot)}"
        if key not in state.notes_given:
            notes.append(key)
    return notes


# --- Questions ------------------------------------------------------------------------------


def _clause_answer(
    domain: Domain, clause_id: str | None, query: str, topic: str | None = None
) -> Answer | None:
    clause = domain.retriever.get(clause_id) if clause_id else None
    if clause is None:
        return None
    quote = clause.text if len(clause.text) <= 320 else domain.retriever.best_sentence(clause, query)
    return Answer(clause_id=clause.id, title=clause.title, line=clause.line, quote=quote, topic=topic)


def _search_answer(state: TaskState, domain: Domain, query: str) -> Answer | None:
    hits = domain.retriever.search(query, line=state.line, k=1)
    if not hits:
        return None
    clause = hits[0].clause
    quote = domain.retriever.best_sentence(clause, query)
    return Answer(clause_id=clause.id, title=clause.title, line=clause.line, quote=quote)


def _why(state: TaskState, nlu: NLUResult, domain: Domain, text: str) -> Answer | None:
    """'Why do they need my passport?': cite the clause behind that checklist item. Without a
    named document, explain the current refusal, or search the policy wording."""
    doc = nlu.about
    catalogue = domain.engine.rules.documents
    if doc in catalogue:
        item = state.checklist.item(doc) if state.checklist else None
        clause_id = item.clause if item else catalogue[doc].clause
        if clause_id:
            return _clause_answer(domain, clause_id, text, topic=catalogue[doc].label)
    if state.step == Step.BLOCKED and state.eligibility and state.eligibility.reasons:
        reason = state.eligibility.reasons[0]
        if reason.clause:
            return _clause_answer(domain, reason.clause, reason.message)
    return _search_answer(state, domain, text)


def _coverage(state: TaskState, domain: Domain, text: str) -> Answer | None:
    return _search_answer(state, domain, text)
