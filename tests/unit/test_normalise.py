from datetime import date

import pytest

from claimcheck.nlu.normalise import (
    find_amounts,
    normalise_slots,
    parse_amount,
    parse_bool,
    parse_date,
    parse_enum,
)

TODAY = date(2026, 12, 6)


@pytest.mark.parametrize(
    "text,prefer,expected",
    [
        ("yesterday", "past", date(2026, 12, 5)),
        ("last night", "past", date(2026, 12, 5)),  # UC2
        ("day before yesterday", "past", date(2026, 12, 4)),
        ("3 days ago", "past", date(2026, 12, 3)),
        ("14th December", "future", date(2026, 12, 14)),  # UC1 admission
        ("2nd December", "past", date(2026, 12, 2)),  # UC5 discharge
        ("on the 2nd of december", "past", date(2026, 12, 2)),
        ("12/11/2026", "past", date(2026, 11, 12)),  # day first (Indian order)
        ("2026-12-02", "past", date(2026, 12, 2)),
        ("Dec 2", "past", date(2026, 12, 2)),
        ("tomorrow", "future", date(2026, 12, 7)),
        ("next week", "future", None),  # a period, not a day: ask instead of guessing
        ("this month", "past", None),
        ("soon", "future", None),
        ("asdf", "past", None),
        ("", "past", None),
    ],
)
def test_parse_date(text, prefer, expected):
    assert parse_date(text, TODAY, prefer=prefer) == expected


@pytest.mark.parametrize(
    "text,today,expected",
    [
        ("25 Dec", date(2026, 12, 6), date(2026, 12, 25)),  # this year, so it gets flagged as future
        ("30 Nov", date(2027, 1, 5), date(2026, 11, 30)),  # far ahead this year, so last year
        ("yesterday", date(2027, 1, 1), date(2026, 12, 31)),
    ],
)
def test_past_dates_without_a_year(text, today, expected):
    assert parse_date(text, today, prefer="past") == expected


@pytest.mark.parametrize(
    "text,today,expected",
    [
        ("14 Dec", date(2026, 12, 6), date(2026, 12, 14)),  # UC1: still ahead this year
        ("4 Dec", date(2026, 12, 6), date(2026, 12, 4)),  # VT5a: two days ago, not 4 Dec 2027
        ("6 Dec", date(2026, 12, 6), date(2026, 12, 6)),  # today
        ("10 Nov", date(2026, 12, 6), date(2026, 11, 10)),  # within a month: this year
        ("1 Nov", date(2026, 12, 6), date(2027, 11, 1)),  # over a month ago: next year
        ("2 Jan", date(2026, 12, 6), date(2027, 1, 2)),  # across the new year
        ("30 Dec", date(2027, 1, 5), date(2026, 12, 30)),  # recent, just before the new year
        ("tomorrow", date(2026, 12, 31), date(2027, 1, 1)),
        ("monday", date(2026, 12, 31), date(2027, 1, 4)),  # a weekday is always the next one
    ],
)
def test_planned_dates_without_a_year(text, today, expected):
    assert parse_date(text, today, prefer="future") == expected


def test_uc4_date_depends_on_today():
    assert parse_date("10 Dec", date(2026, 12, 16), "past") == date(2026, 12, 10)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("₹1,45,000", 145000),
        ("1.45 lakh", 145000),
        ("1.45 lakhs", 145000),
        ("Rs. 60,000", 60000),
        ("rs 60000", 60000),
        ("INR 2500", 2500),
        ("60k", 60000),
        ("2 crore", 20000000),
        ("145000", 145000),
        ("1,45,000 rupees", 145000),
        (145000, 145000),
        ("the bill is about 1.5 lac", 150000),
        ("nothing here", None),
        (True, None),
        (-5, None),
    ],
)
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


def test_find_amounts_ignores_years_and_small_numbers():
    assert find_amounts("in 2026 I had 3 visits costing ₹4,500") == [(4500, "₹4,500")]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("yes", True),
        ("Yeah, already filed", True),
        ("sure", True),
        ("not yet", False),  # UC2
        ("No.", False),
        ("I haven't", False),
        ("nobody", False),
        ("outpatient", False),
        ("maybe", None),
        ("", None),
        (False, False),
    ],
)
def test_parse_bool(text, expected):
    assert parse_bool(text) is expected


@pytest.mark.parametrize(
    "slot,text,expected",
    [
        ("baggage_issue", "lost", "lost"),
        ("baggage_issue", "it never arrived", "lost"),
        ("baggage_issue", "came a day late", "delayed"),
        ("cancellation_reason", "my visa got rejected", "visa_rejection"),
        ("cancellation_reason", "I was sick", "illness"),
        ("cancellation_reason", "grandmother passed away", "family_emergency"),
        ("cancellation_reason", "changed my mind", "other"),
        ("cancellation_reason", "family emergency", "family_emergency"),
        ("baggage_issue", "purple", None),
    ],
)
def test_parse_enum(engine, slot, text, expected):
    assert parse_enum(slot, text, engine.slot_spec(slot).values) == expected


def test_normalise_slots_reports_what_failed(engine):
    types = {n: {"type": s.type, "values": s.values} for n, s in engine.rules.slots.items()}
    raw = {
        "incident_date": "last night",
        "claim_amount": "1.45 lakh",
        "police_report_filed": "not yet",
        "discharge_date": "whenever",
        "hospital_name": "  City Care ",
        "unknown_slot": "x",
        "baggage_issue": "",
    }
    clean, failed = normalise_slots(raw, types, TODAY)
    assert clean == {
        "incident_date": "2026-12-05",
        "claim_amount": 145000,
        "police_report_filed": False,
        "hospital_name": "City Care",
    }
    assert failed == {"discharge_date": "whenever"}
