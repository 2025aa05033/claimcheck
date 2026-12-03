"""Orchestrator priority rules, one test per rule, with hand-built states and NLU results."""

from datetime import date

import pytest

from claimcheck.config import DEFAULT_DATA_DIR
from claimcheck.dialogue import orchestrator, tracker
from claimcheck.dialogue.services import Domain
from claimcheck.dialogue.state import PendingConfirmation, Step, TaskState
from claimcheck.nlu.schema import Intent, NLUResult

T = date(2026, 12, 6)


@pytest.fixture(scope="module")
def domain():
    return Domain.from_dir(DEFAULT_DATA_DIR, retriever_mode="bm25")


def decide(domain, slots=None, intent="provide_info", state=None, today=T, text="", **nlu_kw):
    result = NLUResult(intent=Intent(intent), slots=slots or {}, **nlu_kw)
    ev = tracker.apply(state or TaskState(session_id="s"), result, domain, today)
    return orchestrator.next_action(ev.state, result, ev, domain, today, text), ev.state


def test_1_pending_confirmation_comes_first(domain):
    s = TaskState(session_id="s")
    s.pending_confirmation = PendingConfirmation(value="health.reimbursement", reason="x", turn=1)
    a, _ = decide(domain, slots={"incident_date": "2026-12-45"}, state=s)
    assert a.kind == "ask_confirmation" and a.step == Step.CONFIRMING


def test_2_invalid_slot_is_asked_again_with_its_hint(domain):
    a, _ = decide(domain, slots={"policy_number": "MOT-2026-158", "claim_type": "motor.theft"})
    assert a.kind == "ask_slot" and a.slots_to_ask == ["policy_number"] and "4 digits" in a.hint


def test_3_missing_policy_number_is_asked_for(domain):
    a, _ = decide(domain, slots={"claim_type": "motor.theft"})
    assert a.kind == "ask_slot" and a.slots_to_ask == ["policy_number"]
    assert "empathy" in a.notes


def test_4_claim_type_options_come_from_the_policy_cover(domain):
    a, _ = decide(domain, slots={"policy_number": "MOT-2026-0477"})
    assert a.kind == "ask_claim_type" and a.options == ["motor.own_damage", "motor.theft"]


def test_5_uncovered_claim_is_blocked_with_alternatives(domain):
    a, _ = decide(domain, slots={"policy_number": "MOT-2026-0158", "claim_type": "motor.theft"})
    assert a.kind == "blocked" and a.step == Step.BLOCKED
    assert a.reasons[0].clause == "MOT-2.1" and a.reasons[0].alternatives == ["motor.third_party"]


def test_5_non_network_hospital_proposes_a_switch_needing_confirmation(domain):
    a, _ = decide(
        domain,
        slots={
            "policy_number": "HLT-2026-0042",
            "claim_type": "health.cashless",
            "hospital_name": "City Care",
        },
    )
    assert a.kind == "propose_switch" and a.step == Step.CONFIRMING
    assert a.pending.value == "health.reimbursement"


def test_5_declined_proposal_is_not_repeated(domain):
    s = TaskState(session_id="s", declined=["switch_claim_type:health.reimbursement"])
    a, _ = decide(
        domain,
        slots={
            "policy_number": "HLT-2026-0042",
            "claim_type": "health.cashless",
            "hospital_name": "City Care",
        },
        state=s,
    )
    assert a.kind == "blocked"


def test_6_two_yes_no_questions_are_asked_together(domain):
    a, _ = decide(
        domain,
        slots={
            "policy_number": "MOT-2026-0311",
            "claim_type": "motor.own_damage",
            "incident_date": "2026-12-05",
        },
    )
    assert a.kind == "ask_slot" and a.slots_to_ask == ["third_party_involved", "vehicle_drivable"]


def test_6_good_news_from_passed_checks_is_noted_once(domain):
    a, _ = decide(
        domain,
        slots={"policy_number": "HLT-2026-0042", "claim_type": "health.cashless", "hospital_name": "Sunrise"},
    )
    assert "network_hospital:Sunrise Multispeciality Hospital" in a.notes  # stored under its official name
    assert a.slots_to_ask == ["admission_date"]


def test_7_all_details_build_the_checklist(domain):
    a, _ = decide(
        domain,
        slots={
            "policy_number": "HLT-2026-0042",
            "claim_type": "health.cashless",
            "hospital_name": "Sunrise",
            "admission_date": "2026-12-14",
        },
    )
    assert a.kind == "checklist_ready" and a.step == Step.TRACKING_DOCS
    assert [i.doc_id for i in a.checklist.items][0] == "pre_auth_form"


def test_7_documents_reported_earlier_are_already_ticked(domain):
    s = TaskState(session_id="s", docs_reported=["pir_report"])
    a, _ = decide(
        domain,
        slots={
            "policy_number": "TRV-2026-0077",
            "claim_type": "travel.baggage",
            "incident_date": "2026-12-10",
            "baggage_issue": "lost",
        },
        state=s,
        today=date(2026, 12, 16),
    )
    assert a.checklist.item("pir_report").provided


def test_8_last_missing_document_finishes_the_claim(domain, policies):
    s = TaskState(session_id="s")
    a, s = decide(
        domain,
        slots={
            "policy_number": "TRV-2026-0077",
            "claim_type": "travel.baggage",
            "incident_date": "2026-12-10",
            "baggage_issue": "lost",
        },
        state=s,
        today=date(2026, 12, 16),
    )
    s.checklist, s.step = a.checklist, a.step
    a, _ = decide(
        domain,
        intent="report_documents",
        documents_provided=["pir_report", "boarding_pass", "flight_tickets", "passport_copy"],
        state=s,
        today=date(2026, 12, 16),
    )
    assert a.kind == "done" and a.step == Step.DONE


def test_questions_are_answered_then_the_pending_question_follows(domain):
    a, _ = decide(
        domain,
        intent="ask_coverage",
        slots={"policy_number": "HLT-2026-0042"},
        text="does my policy cover dental treatment?",
    )
    assert a.kind == "answer_coverage" and a.answer.clause_id == "HLT-3.2"
    assert a.follow_up.kind == "ask_claim_type"


def test_why_question_cites_the_checklist_items_clause(domain):
    s = TaskState(session_id="s")
    a, s = decide(
        domain,
        slots={
            "policy_number": "TRV-2026-0077",
            "claim_type": "travel.baggage",
            "incident_date": "2026-12-10",
            "baggage_issue": "lost",
        },
        state=s,
        today=date(2026, 12, 16),
    )
    s.checklist, s.step = a.checklist, a.step
    a, _ = decide(
        domain,
        intent="ask_why",
        about="passport_copy",
        state=s,
        text="why passport?",
        today=date(2026, 12, 16),
    )
    assert a.answer.clause_id == "TRV-6.1" and a.follow_up is None  # nothing pending to re-ask


def test_why_when_blocked_explains_the_refusal_clause(domain):
    a, s = decide(domain, slots={"policy_number": "MOT-2026-0158", "claim_type": "motor.theft"})
    s.step, s.eligibility = a.step, a.eligibility
    a, _ = decide(domain, intent="ask_why", state=s, text="why not?")
    assert a.answer.clause_id == "MOT-2.1"


@pytest.mark.parametrize(
    "intent,warnings,kind",
    [
        ("request_human", [], "handoff"),
        ("restart", [], "restart"),
        ("out_of_scope", ["input_guard:injection"], "refuse"),
        ("out_of_scope", [], "out_of_scope"),  # then the greeting, as follow-up
        ("greet_or_bye", [], "greet"),
    ],
)
def test_conversation_control(domain, intent, warnings, kind):
    a, _ = decide(domain, intent=intent, warnings=warnings)
    assert a.kind == kind


def test_out_of_scope_mid_conversation_reasks_the_question(domain):
    s = TaskState(session_id="s")
    _, s = decide(domain, slots={"policy_number": "MOT-2026-0311"}, state=s)
    a, _ = decide(domain, intent="out_of_scope", state=s)
    assert a.kind == "out_of_scope" and a.follow_up.kind == "ask_claim_type"
