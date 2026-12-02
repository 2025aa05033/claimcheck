"""Dialogue state tracker, driven by hand-written NLU results (no NLU needed, as the design's
module boundaries promise)."""

from datetime import date

import pytest

from claimcheck.config import DEFAULT_DATA_DIR
from claimcheck.dialogue import tracker
from claimcheck.dialogue.services import Domain
from claimcheck.dialogue.state import PendingConfirmation, SlotValue, Step, TaskState
from claimcheck.nlu.schema import Intent, NLUResult

T = date(2026, 12, 6)


@pytest.fixture(scope="module")
def domain():
    return Domain.from_dir(DEFAULT_DATA_DIR, retriever_mode="bm25")


def nlu(intent="provide_info", **kw):
    return NLUResult(intent=Intent(intent), **kw)


def run(domain, state, result):
    return tracker.apply(state, result, domain, T)


def test_fills_empty_slots_and_verifies_the_policy(domain):
    r = run(
        domain,
        TaskState(session_id="s"),
        nlu(slots={"policy_number": "MOT-2026-0311", "incident_date": "2026-12-05"}),
    )
    s = r.state
    assert s.turn == 1 and r.policy_found
    assert s.slots["policy_number"].status == "verified"
    assert s.policy["cover"] == "comprehensive" and s.line == "motor"
    assert s.values()["incident_date"] == "2026-12-05"
    assert r.corrections == [] and set(r.filled) == {"policy_number", "incident_date"}


@pytest.mark.parametrize(
    "number,phrase",
    [
        ("MOT-2026-158", "Policy numbers have the form"),
        ("MOT-2026-9999", "couldn't find policy MOT-2026-9999"),
    ],
)
def test_bad_policy_numbers_are_marked_invalid_with_a_hint(domain, number, phrase):
    r = run(domain, TaskState(session_id="s"), nlu(slots={"policy_number": number}))
    assert r.state.slots["policy_number"].status == "invalid"
    assert phrase in r.invalid["policy_number"]
    assert r.state.policy is None


def test_future_incident_date_is_invalid_n3(domain):
    r = run(domain, TaskState(session_id="s"), nlu(slots={"incident_date": "2026-12-25"}))
    assert r.state.slots["incident_date"].status == "invalid"
    assert "is in the future" in r.invalid["incident_date"]


def test_unparseable_value_from_nlu_is_marked_invalid(domain):
    r = run(domain, TaskState(session_id="s"), nlu(invalid_slots={"discharge_date": "the 45th"}))
    assert r.state.slots["discharge_date"].status == "invalid"


def test_unreadable_value_for_a_detail_the_claim_does_not_use_is_ignored(domain):
    s = run(
        domain,
        TaskState(session_id="s"),
        nlu(slots={"policy_number": "HLT-2026-0042", "claim_type": "health.cashless"}),
    ).state
    r = run(domain, s, nlu(invalid_slots={"procedure_date": "next week"}))
    assert "procedure_date" not in r.state.slots and r.invalid == {}


def test_hospital_names_are_stored_under_their_official_name(domain):
    r = run(domain, TaskState(session_id="s"), nlu(slots={"hospital_name": "sunrise multispecialty"}))
    assert r.state.values()["hospital_name"] == "Sunrise Multispeciality Hospital"
    r = run(domain, TaskState(session_id="s"), nlu(slots={"hospital_name": "  Apollo Spectra "}))
    assert r.state.values()["hospital_name"] == "Apollo Spectra"  # unknown names kept as typed


def test_a_different_value_is_a_logged_correction(domain):
    s = TaskState(session_id="s", slots={"incident_date": SlotValue(value="2026-12-05", turn=1)}, turn=1)
    r = run(domain, s, nlu("correct_info", slots={"incident_date": "2026-12-04"}))
    (c,) = r.corrections
    assert (c.slot, c.old, c.new, c.turn, c.source) == (
        "incident_date",
        "2026-12-05",
        "2026-12-04",
        2,
        "user",
    )
    assert r.state.corrections == [c]


def test_same_value_again_is_not_a_correction(domain):
    s = TaskState(session_id="s", slots={"incident_date": SlotValue(value="2026-12-05", turn=1)})
    assert run(domain, s, nlu(slots={"incident_date": "2026-12-05"})).corrections == []


def test_uc2_claim_type_change_keeps_shared_slots_and_drops_old_ones(domain):
    s = run(
        domain,
        TaskState(session_id="s"),
        nlu(
            slots={
                "policy_number": "MOT-2026-0311",
                "claim_type": "motor.own_damage",
                "incident_date": "2026-12-05",
                "vehicle_drivable": True,
            }
        ),
    ).state
    r = run(domain, s, nlu("correct_info", slots={"claim_type": "motor.theft"}))
    assert r.claim_type_changed == ("motor.own_damage", "motor.theft")
    assert r.state.claim_type == "motor.theft"
    assert "incident_date" in r.state.slots  # shared with theft
    assert "vehicle_drivable" not in r.state.slots and r.dropped_slots == ["vehicle_drivable"]
    assert r.state.policy_number == "MOT-2026-0311"  # never asked again


def test_claim_type_change_after_checklist_keeps_it_for_carry_over(domain, policies):
    s = TaskState(session_id="s")
    s = run(domain, s, nlu(slots={"policy_number": "MOT-2026-0311", "claim_type": "motor.own_damage"})).state
    s.checklist = domain.engine.build_checklist(
        policies.lookup("MOT-2026-0311"),
        "motor.own_damage",
        {"incident_date": "2026-12-05", "third_party_involved": False, "vehicle_drivable": True},
        T,
    )
    s.step = Step.TRACKING_DOCS
    r = run(domain, s, nlu("correct_info", slots={"claim_type": "motor.theft"}))
    assert r.state.checklist is None and r.state.previous_checklist is not None
    assert r.state.step == Step.COLLECTING


def test_changing_a_checklist_detail_marks_it_stale(domain, policies):
    s = TaskState(session_id="s")
    s = run(domain, s, nlu(slots={"policy_number": "MOT-2026-0311", "claim_type": "motor.theft"})).state
    s.checklist = domain.engine.build_checklist(
        policies.lookup("MOT-2026-0311"),
        "motor.theft",
        {"incident_date": "2026-12-05", "police_report_filed": False},
        T,
    )
    s.slots["police_report_filed"] = SlotValue(value=False, turn=1)
    r = run(domain, s, nlu(slots={"police_report_filed": True}))
    assert r.state.checklist_stale and r.corrections[0].slot == "police_report_filed"


def test_pending_confirmation_yes_applies_the_proposal(domain):
    s = run(
        domain,
        TaskState(session_id="s"),
        nlu(slots={"policy_number": "HLT-2026-0042", "claim_type": "health.cashless"}),
    ).state
    s.pending_confirmation = PendingConfirmation(
        value="health.reimbursement", reason="not in network", turn=1
    )
    r = run(
        domain,
        s,
        nlu("confirm", slots={"claim_type": "health.reimbursement", "discharge_date": "2026-12-02"}),
    )
    assert r.confirmed is True and r.state.pending_confirmation is None
    assert r.state.claim_type == "health.reimbursement"
    assert r.corrections[0].source == "confirmed_proposal"
    assert r.state.values()["discharge_date"] == "2026-12-02"  # details in the same message are kept


def test_pending_confirmation_no_records_the_refusal(domain):
    s = run(
        domain,
        TaskState(session_id="s"),
        nlu(slots={"policy_number": "HLT-2026-0042", "claim_type": "health.cashless"}),
    ).state
    s.pending_confirmation = PendingConfirmation(value="health.reimbursement", reason="x", turn=1)
    r = run(domain, s, nlu("deny"))
    assert r.confirmed is False and r.state.claim_type == "health.cashless"
    assert r.state.declined == ["switch_claim_type:health.reimbursement"]


def test_other_messages_leave_a_pending_confirmation_waiting(domain):
    s = TaskState(session_id="s")
    s.pending_confirmation = PendingConfirmation(value="health.reimbursement", reason="x", turn=1)
    r = run(domain, s, nlu("ask_why"))
    assert r.state.pending_confirmation is not None and r.confirmed is None


def test_documents_reported_before_and_after_the_checklist(domain, policies):
    s = run(
        domain, TaskState(session_id="s"), nlu("report_documents", documents_provided=["pir_report"])
    ).state
    assert s.docs_reported == ["pir_report"]
    s.checklist = domain.engine.build_checklist(
        policies.lookup("TRV-2026-0077"),
        "travel.baggage",
        {"incident_date": "2026-12-10", "baggage_issue": "lost"},
        T,
    )
    r = run(domain, s, nlu("report_documents", documents_provided=["boarding_pass", "fir_copy"]))
    assert r.marked.marked == ["boarding_pass"] and r.marked.not_needed == ["fir_copy"]
    assert r.state.checklist.item("boarding_pass").provided
    assert r.state.docs_reported == ["pir_report", "boarding_pass", "fir_copy"]


def test_restart_clears_the_task_but_keeps_the_session(domain):
    s = run(domain, TaskState(session_id="s"), nlu(slots={"policy_number": "MOT-2026-0311"})).state
    r = run(domain, s, nlu("restart"))
    assert r.restarted and r.state.session_id == "s" and r.state.slots == {} and r.state.policy is None


def test_switching_policy_line_drops_the_old_claim_type(domain):
    s = run(
        domain,
        TaskState(session_id="s"),
        nlu(slots={"policy_number": "MOT-2026-0311", "claim_type": "motor.theft"}),
    ).state
    r = run(domain, s, nlu("correct_info", slots={"policy_number": "TRV-2026-0077"}))
    assert r.state.line == "travel" and r.state.claim_type is None
    assert r.corrections[0].slot == "policy_number"


def test_apply_does_not_mutate_the_input_state(domain):
    s = TaskState(session_id="s")
    run(domain, s, nlu(slots={"policy_number": "MOT-2026-0311"}))
    assert s.turn == 0 and s.slots == {}
