import json
from datetime import date

import pytest

from claimcheck.domain import checklist as cl


@pytest.fixture
def baggage(engine, policies):
    return engine.build_checklist(
        policies.lookup("TRV-2026-0077"),
        "travel.baggage",
        {"incident_date": "2026-12-10", "baggage_issue": "lost"},
        date(2026, 12, 16),
    )


def test_uc4_documents_tracked_over_turns(baggage):
    assert [i.doc_id for i in cl.missing(baggage)] == [
        "pir_report",
        "boarding_pass",
        "flight_tickets",
        "passport_copy",
    ]

    step1 = cl.mark_provided(baggage, ["pir_report", "boarding_pass"])
    assert step1.marked == ["pir_report", "boarding_pass"]
    assert [i.doc_id for i in cl.missing(step1.checklist)] == ["flight_tickets", "passport_copy"]

    step2 = cl.mark_provided(step1.checklist, ["flight_tickets"])
    assert [i.doc_id for i in cl.missing(step2.checklist)] == ["passport_copy"]
    assert not cl.is_complete(step2.checklist)

    done = cl.mark_provided(step2.checklist, ["passport_copy"]).checklist
    assert cl.is_complete(done)  # the optional receipts never block completion


def test_mark_provided_reports_repeats_and_unrelated_documents(baggage):
    first = cl.mark_provided(baggage, ["pir_report"]).checklist
    result = cl.mark_provided(first, ["pir_report", "fir_copy", "pir_report"])
    assert result.marked == [] and result.already == ["pir_report"] and result.not_needed == ["fir_copy"]


def test_mark_provided_does_not_mutate_the_input(baggage):
    cl.mark_provided(baggage, ["pir_report"])
    assert not baggage.item("pir_report").provided


def test_carry_over_with_no_previous_checklist(baggage):
    merged, diff = cl.carry_over(None, baggage)
    assert merged == baggage and not diff.changed


def test_markdown_export(baggage):
    md = cl.export(cl.mark_provided(baggage, ["pir_report"]).checklist, "markdown")
    assert md.startswith("## Travel · Baggage loss or delay · TRV-2026-0077")
    assert "**Submit documents by 9 Jan 2027** (TRV-4.1)" in md
    assert "- [x] Property Irregularity Report (PIR) from the airline (TRV-6.2)" in md
    assert "- [ ] Passport copy (front & back, with entry and exit stamps) (TRV-6.1)" in md
    assert "### Only if it applies to you" in md
    assert "_3 required items still missing._" in md


def test_json_export_round_trips(baggage):
    data = json.loads(cl.export(baggage, "json"))
    assert data["claim_type"] == "travel.baggage"
    assert data["deadlines"][0]["due"] == "2027-01-09"


def test_export_rejects_unknown_format(baggage):
    with pytest.raises(ValueError):
        cl.export(baggage, "pdf")
