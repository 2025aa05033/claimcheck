"""Rules engine behaviour, organised around the five use cases and the edge-case policies."""

from datetime import date

import pytest

from claimcheck.domain import checklist as cl
from claimcheck.domain.rules_engine import condition_holds


def ids(checklist, stage="required"):
    return [i.doc_id for i in checklist.items if i.stage == stage]


# --- Coverage and claim types ---------------------------------------------------------------


def test_covered_claim_types_follow_the_policy_cover(engine, policies):
    assert engine.covered_claim_types(policies.lookup("MOT-2026-0311")) == [
        "motor.own_damage",
        "motor.theft",
        "motor.third_party",
    ]
    assert engine.covered_claim_types(policies.lookup("MOT-2026-0158")) == ["motor.third_party"]
    assert engine.covered_claim_types(policies.lookup("MOT-2026-0477")) == ["motor.own_damage", "motor.theft"]
    assert engine.covered_claim_types(policies.lookup("TRV-2026-0123")) == ["travel.medical"]


def test_uc3_theft_on_third_party_only_policy_is_refused_citing_mot_2_1(engine, policies, today):
    result = engine.check_eligibility(policies.lookup("MOT-2026-0158"), "motor.theft", {}, today)
    assert not result.ok
    reason = result.reasons[0]
    assert reason.code == "not_covered"
    assert reason.clause == "MOT-2.1"
    assert reason.alternatives == ["motor.third_party"]


def test_claim_for_a_different_line_is_refused(engine, policies, today):
    result = engine.check_eligibility(policies.lookup("HLT-2026-0042"), "travel.baggage", {}, today)
    assert result.reasons[0].code == "wrong_line"


def test_medical_only_travel_plan_does_not_cover_baggage(engine, policies, today):
    result = engine.check_eligibility(policies.lookup("TRV-2026-0123"), "travel.baggage", {}, today)
    assert result.reasons[0].clause == "TRV-2.4"


# --- UC1: health cashless -------------------------------------------------------------------


def test_uc1_cashless_at_network_hospital(engine, policies, today):
    policy = policies.lookup("HLT-2026-0042")
    slots = {"hospital_name": "Sunrise Multispeciality", "admission_date": "2026-12-14"}
    assert engine.check_eligibility(policy, "health.cashless", slots, today).ok
    checklist = engine.build_checklist(policy, "health.cashless", slots, today)
    assert ids(checklist) == ["pre_auth_form", "health_id_card", "treatment_estimate", "photo_id"]
    assert all(i.clause == "HLT-5.1" for i in checklist.items)
    (pre_auth,) = checklist.deadlines
    assert pre_auth.due == date(2026, 12, 12) and not pre_auth.passed


def test_eligibility_reports_pending_checks_until_slots_arrive(engine, policies, today):
    result = engine.check_eligibility(policies.lookup("HLT-2026-0042"), "health.cashless", {}, today)
    assert result.ok and set(result.pending_checks) == {"policy_active", "waiting_period", "network_hospital"}


# --- UC5: non-network hospital -> reimbursement, KYC threshold -----------------------------


def test_uc5_non_network_hospital_suggests_reimbursement(engine, policies, today):
    policy = policies.lookup("HLT-2026-0042")
    slots = {"hospital_name": "City Care Clinic", "admission_date": "2026-11-28"}
    result = engine.check_eligibility(policy, "health.cashless", slots, today)
    assert not result.ok
    assert result.reasons[0].code == "non_network"
    assert result.reasons[0].alternatives == ["health.reimbursement"]


def test_unknown_hospital_is_treated_as_non_network(engine, policies, today):
    slots = {"hospital_name": "Some Unknown Hospital", "admission_date": "2026-12-14"}
    result = engine.check_eligibility(policies.lookup("HLT-2026-0042"), "health.cashless", slots, today)
    assert result.reasons[0].code == "non_network"


@pytest.mark.parametrize("amount,has_kyc", [(145000, True), (100001, True), (100000, False), (60000, False)])
def test_uc5_kyc_and_cheque_only_above_one_lakh(engine, policies, today, amount, has_kyc):
    slots = {"hospital_name": "City Care Clinic", "discharge_date": "2026-12-02", "claim_amount": amount}
    checklist = engine.build_checklist(policies.lookup("HLT-2026-0042"), "health.reimbursement", slots, today)
    docs = ids(checklist)
    assert ("kyc_documents" in docs) is has_kyc
    assert ("cancelled_cheque" in docs) is has_kyc
    if has_kyc:
        assert checklist.item("kyc_documents").clause == "HLT-5.3"
    (submit,) = checklist.deadlines
    assert submit.due == date(2027, 1, 1)


# --- UC2: motor accident, then theft --------------------------------------------------------


def test_uc2_own_damage_then_theft_rebuilds_the_checklist(engine, policies, today):
    policy = policies.lookup("MOT-2026-0311")
    accident = engine.build_checklist(
        policy,
        "motor.own_damage",
        {"incident_date": "2026-12-05", "third_party_involved": False, "vehicle_drivable": True},
        today,
    )
    accident = cl.mark_provided(accident, ["rc_copy", "accident_photos"]).checklist

    theft = engine.build_checklist(
        policy, "motor.theft", {"incident_date": "2026-12-05", "police_report_filed": False}, today
    )
    merged, diff = cl.carry_over(accident, theft)

    assert ids(merged)[0] == "file_fir_first"  # the blocking action comes first
    assert merged.item("file_fir_first").kind == "action"
    assert {i.doc_id for i in diff.removed} == {"repair_estimate", "accident_photos"}
    assert {i.doc_id for i in diff.added} >= {"file_fir_first", "fir_copy", "both_original_keys"}
    assert merged.item("rc_copy").provided  # progress carried over
    assert diff.carried_over == ["rc_copy"]
    assert ids(merged, "final") == ["non_traceable_certificate"]
    fir = next(d for d in merged.deadlines if d.id == "fir")
    assert fir.due == date(2026, 12, 7)


def test_theft_with_fir_already_filed_has_no_fir_action_or_deadline(engine, policies, today):
    checklist = engine.build_checklist(
        policies.lookup("MOT-2026-0311"),
        "motor.theft",
        {"incident_date": "2026-12-05", "police_report_filed": True},
        today,
    )
    assert "file_fir_first" not in ids(checklist)
    assert [d.id for d in checklist.deadlines] == ["submit"]


@pytest.mark.parametrize(
    "third_party,drivable,extra",
    [(False, True, set()), (True, True, {"fir_copy"}), (False, False, {"towing_receipt"})],
)
def test_own_damage_conditional_documents(engine, policies, today, third_party, drivable, extra):
    slots = {"incident_date": "2026-12-05", "third_party_involved": third_party, "vehicle_drivable": drivable}
    docs = set(
        ids(engine.build_checklist(policies.lookup("MOT-2026-0311"), "motor.own_damage", slots, today))
    )
    base = {"claim_form", "rc_copy", "driving_licence", "repair_estimate", "accident_photos"}
    assert docs == base | extra


def test_late_motor_intimation_is_flagged_not_refused(engine, policies, today):
    policy = policies.lookup("MOT-2026-0311")
    slots = {"incident_date": "2026-11-30", "police_report_filed": True}
    result = engine.check_eligibility(policy, "motor.theft", slots, today)
    assert result.ok
    assert [f.code for f in result.flags] == ["late_intimation"]
    assert result.flags[0].clause == "MOT-4.1"
    on_time = engine.check_eligibility(policy, "motor.theft", {**slots, "incident_date": "2026-12-05"}, today)
    assert on_time.flags == []


# --- UC4: travel baggage --------------------------------------------------------------------


def test_uc4_baggage_within_trip(engine, policies):
    today = date(2026, 12, 16)
    policy = policies.lookup("TRV-2026-0077")
    slots = {"incident_date": "2026-12-10", "baggage_issue": "lost"}
    assert engine.check_eligibility(policy, "travel.baggage", slots, today).ok
    checklist = engine.build_checklist(policy, "travel.baggage", slots, today)
    assert ids(checklist) == ["pir_report", "boarding_pass", "flight_tickets", "passport_copy"]
    assert ids(checklist, "optional") == ["high_value_item_receipts"]
    assert checklist.item("passport_copy").clause == "TRV-6.1"
    assert checklist.item("pir_report").clause == "TRV-6.2"
    assert checklist.item("high_value_item_receipts").clause == "TRV-6.4"
    assert checklist.deadlines[0].due == date(2027, 1, 9)


def test_delayed_baggage_adds_emergency_purchase_receipts(engine, policies):
    slots = {"incident_date": "2026-12-10", "baggage_issue": "delayed"}
    checklist = engine.build_checklist(
        policies.lookup("TRV-2026-0077"), "travel.baggage", slots, date(2026, 12, 16)
    )
    assert "emergency_purchase_receipts" in ids(checklist)


def test_incident_outside_trip_dates_is_refused(engine, policies, today):
    result = engine.check_eligibility(
        policies.lookup("TRV-2026-0031"), "travel.baggage", {"incident_date": "2026-10-12"}, today
    )
    assert result.reasons[0].code == "outside_trip" and result.reasons[0].clause == "TRV-1.1"


# --- Other edge-case policies ---------------------------------------------------------------


def test_expired_policy_refuses_a_recent_event(engine, policies, today):
    result = engine.check_eligibility(
        policies.lookup("HLT-2025-0107"), "health.reimbursement", {"discharge_date": "2026-11-20"}, today
    )
    reason = result.reasons[0]
    assert reason.code == "policy_inactive" and reason.clause == "HLT-3.3"
    assert "ended on 14 Oct 2026" in reason.message


def test_cancelled_policy_mentions_cancellation(engine, policies, today):
    result = engine.check_eligibility(
        policies.lookup("MOT-2026-0555"), "motor.own_damage", {"incident_date": "2026-12-01"}, today
    )
    assert "cancelled on 1 Aug 2026" in result.reasons[0].message


def test_waiting_period_blocks_early_illness(engine, policies, today):
    policy = policies.lookup("HLT-2026-0215")  # started 20 Nov 2026
    early = engine.check_eligibility(policy, "health.day_care", {"procedure_date": "2026-12-01"}, today)
    assert early.reasons[0].code == "waiting_period" and early.reasons[0].clause == "HLT-3.1"
    later = engine.check_eligibility(policy, "health.cashless", {"admission_date": "2026-12-21"}, today)
    assert later.ok


def test_incident_before_policy_start_is_refused(engine, policies, today):
    result = engine.check_eligibility(
        policies.lookup("MOT-2026-0702"), "motor.own_damage", {"incident_date": "2026-08-15"}, today
    )
    assert "only started on 1 Sep 2026" in result.reasons[0].message


@pytest.mark.parametrize(
    "reason,ok,doc",
    [
        ("illness", True, "medical_certificate"),
        ("family_emergency", True, "family_emergency_proof"),
        ("visa_rejection", True, "visa_rejection_letter"),
        ("other", False, None),
    ],
)
def test_trip_cancellation_reasons(engine, policies, today, reason, ok, doc):
    policy = policies.lookup("TRV-2026-0150")
    slots = {"cancellation_date": "2026-12-03", "cancellation_reason": reason}
    result = engine.check_eligibility(policy, "travel.trip_cancellation", slots, today)
    assert result.ok is ok
    if ok:
        assert doc in ids(engine.build_checklist(policy, "travel.trip_cancellation", slots, today))
    else:
        assert result.reasons[0].clause == "TRV-2.3"


def test_cancellation_after_departure_is_refused(engine, policies, today):
    slots = {"cancellation_date": "2026-12-05", "cancellation_reason": "illness"}
    result = engine.check_eligibility(
        policies.lookup("TRV-2026-0077"), "travel.trip_cancellation", slots, today
    )
    assert result.reasons[0].code == "not_before_trip"


# --- Passport loss: the tenth claim type, added through rules.yaml alone -----------------------


def test_passport_loss_needs_comprehensive_travel_cover(engine, policies, today):
    assert "travel.passport_loss" in engine.covered_claim_types(policies.lookup("TRV-2026-0077"))
    result = engine.check_eligibility(policies.lookup("TRV-2026-0123"), "travel.passport_loss", {}, today)
    assert result.reasons[0].code == "not_covered"
    assert result.reasons[0].clause == "TRV-2.4"  # the medical-only plan


def test_passport_loss_reported_to_the_police(engine, policies, today):
    policy = policies.lookup("TRV-2026-0077")
    slots = {"incident_date": "2026-12-05", "reported_to_police": True}
    assert engine.check_eligibility(policy, "travel.passport_loss", slots, today).ok
    checklist = engine.build_checklist(policy, "travel.passport_loss", slots, today)
    assert ids(checklist) == [
        "claim_form", "replacement_passport_copy", "embassy_receipts", "flight_tickets", "photo_id",
        "local_police_report",
    ]  # fmt: skip
    assert checklist.item("embassy_receipts").clause == "TRV-6.6"
    assert [(d.label, d.due) for d in checklist.deadlines] == [("Submit documents by", date(2027, 1, 4))]


def test_unreported_passport_loss_asks_for_the_police_report_first(engine, policies, today):
    policy = policies.lookup("TRV-2026-0077")
    slots = {"incident_date": "2026-12-05", "reported_to_police": False}
    checklist = engine.build_checklist(policy, "travel.passport_loss", slots, today)
    assert ids(checklist)[0] == "report_passport_loss_first"
    assert "local_police_report" not in ids(checklist)
    police = next(d for d in checklist.deadlines if d.label.startswith("Report the loss"))
    assert (police.due, police.clause) == (date(2026, 12, 6), "TRV-6.6")


def test_passport_lost_after_the_trip_is_refused(engine, policies, today):
    slots = {"incident_date": "2026-10-12", "reported_to_police": True}
    result = engine.check_eligibility(policies.lookup("TRV-2026-0031"), "travel.passport_loss", slots, today)
    assert result.reasons[0].code == "outside_trip" and result.reasons[0].clause == "TRV-1.1"


def test_passed_deadline_is_flagged(engine, policies, today):
    slots = {"hospital_name": "City Care", "discharge_date": "2026-10-20", "claim_amount": 5000}
    checklist = engine.build_checklist(policies.lookup("HLT-2026-0042"), "health.reimbursement", slots, today)
    assert checklist.deadlines[0].passed
    assert "submit_deadline_passed" in [f.code for f in checklist.flags]


def test_checklist_needs_every_slot(engine, policies, today):
    with pytest.raises(ValueError, match="missing"):
        engine.build_checklist(
            policies.lookup("HLT-2026-0042"), "health.cashless", {"hospital_name": "x"}, today
        )


# --- Slot validation (negative test N3 relies on these) -------------------------------------


@pytest.mark.parametrize(
    "slot,value,valid",
    [
        ("incident_date", "2026-12-05", True),
        ("incident_date", "2026-12-25", False),  # future
        ("incident_date", "not a date", False),
        ("admission_date", "2026-12-14", True),  # planned admission may be in the future
        ("claim_amount", 145000, True),
        ("claim_amount", -5, False),
        ("claim_amount", True, False),
        ("police_report_filed", False, True),
        ("police_report_filed", "no", False),
        ("baggage_issue", "stolen", False),
        ("claim_type", "motor.theft", True),
        ("claim_type", "pet.vet", False),
    ],
)
def test_validate_slot(engine, today, slot, value, valid):
    assert (engine.validate_slot(slot, value, today) is None) is valid


def test_future_date_message_names_the_date(engine, today):
    assert "25 Dec 2026 is in the future" in engine.validate_slot("incident_date", "2026-12-25", today)


@pytest.mark.parametrize(
    "cond,slots,holds",
    [
        ({"claim_amount": {"gt": 100000}}, {"claim_amount": 145000}, True),
        ({"claim_amount": {"gt": 100000}}, {}, False),
        ({"x": {"in": ["a", "b"]}}, {"x": "b"}, True),
        ({"a": True, "b": 1}, {"a": True, "b": 2}, False),
        (None, {}, True),
    ],
)
def test_condition_holds(cond, slots, holds):
    assert condition_holds(cond, slots) is holds
