from datetime import date

import pytest

from claimcheck.domain.formatting import fmt_date, fmt_inr


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("MOT-2026-0311", "MOT-2026-0311"),
        ("mot 2026 0311", "MOT-2026-0311"),
        ("MOT_2026_0311", "MOT-2026-0311"),
        ("  hlt-2026-0042 ", "HLT-2026-0042"),
        ("MOT–2026–0311", "MOT-2026-0311"),  # en dashes
        ("MOT-2026-158", "MOT-2026-158"),  # kept as typed: never guess the missing digit
    ],
)
def test_normalise(policies, raw, expected):
    assert policies.normalise(raw) == expected


@pytest.mark.parametrize(
    "raw,ok",
    [
        ("MOT-2026-0158", True),
        ("mot 2026 0158", True),
        ("MOT-2026-158", False),
        ("ABC-2026-0001", False),
        ("", False),
    ],
)
def test_validate_format(policies, raw, ok):
    assert policies.validate_format(raw) is ok


def test_lookup_found_and_not_found(policies):
    p = policies.lookup("hlt 2026 0042")
    assert p is not None and p.line == "health" and p.cover == "family_floater"
    assert policies.lookup("HLT-2026-9999") is None  # well-formed but unknown
    assert policies.lookup("MOT-2026-158") is None  # malformed


def test_policy_in_force_respects_period_and_cancellation(policies):
    cancelled = policies.lookup("MOT-2026-0555")
    assert cancelled.in_force_on(date(2026, 7, 31))
    assert not cancelled.in_force_on(date(2026, 8, 1))
    expired = policies.lookup("HLT-2025-0107")
    assert expired.in_force_on(date(2026, 9, 1))  # an old incident is still covered
    assert not expired.in_force_on(date(2026, 12, 1))


@pytest.mark.parametrize(
    "typed,expected,network",
    [
        ("Sunrise Multispeciality", "Sunrise Multispeciality Hospital", True),
        ("sunrise", "Sunrise Multispeciality Hospital", True),
        ("City Care Clinic", "City Care Clinic", False),
        ("citycare", "City Care Clinic", False),
        ("Lotus heart institute", "Lotus Heart Institute", True),
        ("Sunrise Multispecialty hospital", "Sunrise Multispeciality Hospital", True),  # US spelling
        ("seabreeze hosp", "Seabreeze Hospital", True),
        ("Harmony Women and Childrens Hospital", "Harmony Women and Children's Hospital", True),
    ],
)
def test_hospital_directory_matches_typed_names(engine, typed, expected, network):
    h = engine.hospitals.find(typed)
    assert h is not None and h.name == expected and h.network is network


@pytest.mark.parametrize(
    "typed", ["Apollo Spectra", "Some Unknown Hospital", "hospital", "care hospital", ""]
)
def test_hospital_directory_rejects_unknown_or_ambiguous_names(engine, typed):
    # Generic words are ignored, so "Some Unknown Hospital" must not match "Sunrise ... Hospital",
    # and "care hospital" is ambiguous between Metro Care and City Care.
    assert engine.hospitals.find(typed) is None


@pytest.mark.parametrize(
    "amount,text",
    [
        (145000, "₹1,45,000"),
        (100000, "₹1,00,000"),
        (999, "₹999"),
        (12500000, "₹1,25,00,000"),
        (1000, "₹1,000"),
    ],
)
def test_indian_rupee_format(amount, text):
    assert fmt_inr(amount) == text


def test_date_format():
    assert fmt_date(date(2027, 1, 1)) == "1 Jan 2027"
    assert fmt_date("2026-12-12") == "12 Dec 2026"
