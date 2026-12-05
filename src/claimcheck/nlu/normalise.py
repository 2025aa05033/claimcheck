"""Turn raw slot text ("last night", "1.45 lakh", "not yet") into canonical values.

The LLM (or the rules extractor) only copies what the user said. Our code does the date
arithmetic and number parsing, so a deadline can never be wrong because a model miscounted.

Canonical forms stored in the task state:
    date   -> ISO string "2026-12-05"
    amount -> int rupees
    bool   -> True / False
    enum   -> one of the values declared in rules.yaml
    others -> stripped string
"""

from __future__ import annotations

import re
import warnings
from datetime import date, datetime
from typing import Any

# dateparser emits a noisy deprecation warning on import on some Python versions.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import dateparser

# --- Dates ----------------------------------------------------------------------------------

# Phrases that name a period rather than a day. dateparser would happily turn "next week"
# into a date; we'd rather ask (UC1: "next week" must not fill the admission date).
_VAGUE = re.compile(r"\b(next|last|this|coming)\s+(week|month|year|weekend)\b|\bsoon\b|\brecently\b", re.I)
_ORDINAL = re.compile(r"\b(\d{1,2})(st|nd|rd|th)\b", re.I)
# How far from today a year-less date may fall before we take it to mean another year.
_RECENT_DAYS = 31
_PAST_SLOTS = {"incident_date", "discharge_date", "procedure_date", "cancellation_date"}


def parse_date(text: Any, today: date, prefer: str = "past") -> date | None:
    """Parse an absolute or relative date in Indian (day-first) order. None if unparseable/vague."""
    if isinstance(text, date):
        return text
    if text is None:
        return None
    s = str(text).strip()
    if not s or _VAGUE.search(s):
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        pass
    s = _ORDINAL.sub(r"\1", s)
    s = re.sub(r"\b(on|the|of)\b", " ", s, flags=re.I)
    if prefer == "future":
        # A planned date without a year is the next occurrence ("14 Dec" said on 6 Dec), unless
        # that day was only recently: then the user means the one just gone ("4 Dec" said on
        # 6 Dec is an admission that already happened, not one a year away).
        return _recent_yearless(s, today) or _dateparse(s, today, "future")
    # For past events, a date without a year means this year ("25 Dec" said on 6 Dec is a
    # future date and gets flagged), unless that is over a month ahead, in which case the user
    # means last year ("30 Nov" said on 5 Jan).
    this_year = _dateparse(s, today, "current_period")
    if this_year is not None and (this_year - today).days > _RECENT_DAYS:
        return _dateparse(s, today, "past")
    return this_year


def _recent_yearless(text: str, today: date) -> date | None:
    """The day a year-less date names if it fell within the last _RECENT_DAYS, else None.

    Parsing again from a base a year earlier tells a day and month without a year (the result
    moves by exactly one year) from a full date or a weekday (it doesn't).
    """
    this_year = _dateparse(text, today, "current_period")
    year_before = _dateparse(text, _a_year_earlier(today), "current_period")
    if this_year is None or year_before is None or _a_year_earlier(this_year) != year_before:
        return None
    return next((d for d in (this_year, year_before) if 0 <= (today - d).days <= _RECENT_DAYS), None)


def _a_year_earlier(d: date) -> date:
    try:
        return d.replace(year=d.year - 1)
    except ValueError:  # 29 Feb
        return d.replace(year=d.year - 1, day=28)


def _dateparse(text: str, today: date, prefer: str) -> date | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = dateparser.parse(
            text,
            languages=["en"],
            settings={
                "RELATIVE_BASE": datetime(today.year, today.month, today.day),
                "PREFER_DATES_FROM": prefer,
                "DATE_ORDER": "DMY",
                "PREFER_DAY_OF_MONTH": "first",
            },
        )
    return parsed.date() if parsed else None


# --- Amounts --------------------------------------------------------------------------------

_UNITS = {
    "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "l": 100_000,
    "crore": 10_000_000, "crores": 10_000_000, "cr": 10_000_000,
    "k": 1_000, "thousand": 1_000,
}  # fmt: skip
_AMOUNT = re.compile(
    r"(?P<cur>₹|rs\.?|inr|rupees?)?\s*"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<unit>lakhs?|lacs?|crores?|cr|thousand|k|l)?\b\s*(?P<cur2>rupees?|inr|rs)?",
    re.I,
)


def find_amounts(text: str) -> list[tuple[int, str]]:
    """All rupee amounts in free text, as (value, matched text). Bare numbers count only if
    they carry a currency mark or unit, or look like money (>= 1,000 with no other meaning)."""
    out = []
    for m in _AMOUNT.finditer(text or ""):
        num, unit = m.group("num"), (m.group("unit") or "").lower()
        has_cur = bool(m.group("cur") or m.group("cur2"))
        value = float(num.replace(",", "")) * _UNITS.get(unit, 1)
        if not (has_cur or unit or "," in num or value >= 1000):
            continue
        if not (has_cur or unit) and re.fullmatch(r"(19|20)\d{2}", num):
            continue  # a year, not money
        out.append((round(value), m.group(0).strip()))
    return out


def parse_amount(text: Any) -> int | None:
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return round(text) if text > 0 else None
    s = str(text or "").strip()
    if re.fullmatch(r"\d+(\.\d+)?", s):  # a bare number given as the answer to "how much?"
        return round(float(s)) or None
    found = find_amounts(s)
    return found[0][0] if found else None


# --- Yes / no -------------------------------------------------------------------------------

_NO = re.compile(
    r"\b(no|nope|nah|not yet|not|haven'?t|have not|hasn'?t|didn'?t|did not|don'?t|do not|wasn'?t|"
    r"was not|isn'?t|is not|can'?t|cannot|couldn'?t|nobody|no one|none|never|neither|outpatient)\b",
    re.I,
)
_YES = re.compile(
    r"\b(yes|yeah|yep|yup|ya|sure|ok|okay|correct|right|true|done|already|i have|i did|it is|"
    r"filed|admitted|still|of course|definitely|absolutely|go ahead|please do)\b",
    re.I,
)


def parse_bool(text: Any) -> bool | None:
    """'not yet' -> False, 'yes, already filed' -> True, anything else -> None."""
    if isinstance(text, bool):
        return text
    s = str(text or "").strip()
    if not s:
        return None
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    if _NO.search(s):
        return False
    if _YES.search(s):
        return True
    return None


# --- Enumerations ---------------------------------------------------------------------------

ENUM_SYNONYMS: dict[str, dict[str, list[str]]] = {
    "baggage_issue": {
        "lost": ["lost", "missing", "never arrived", "never came", "gone", "misplaced", "stolen"],
        "delayed": ["delayed", "delay", "late", "arrived later", "came later", "next day"],
    },
    "cancellation_reason": {
        "illness": ["ill", "illness", "sick", "fever", "hospitalised", "hospitalized", "surgery", "medical"],
        "family_emergency": ["family", "death", "died", "passed away", "funeral", "emergency"],
        "visa_rejection": ["visa"],
        "other": ["work", "office", "plans changed", "changed my mind", "personal", "other"],
    },
}


def parse_enum(slot: str, text: Any, values: list[str]) -> str | None:
    s = str(text or "").strip().lower().replace("-", " ")
    if not s:
        return None
    norm = s.replace(" ", "_")
    if norm in values:
        return norm
    for value, words in ENUM_SYNONYMS.get(slot, {}).items():
        if value in values and any(re.search(rf"\b{re.escape(w)}\b", s) for w in words):
            return value
    return None


# --- All slots ------------------------------------------------------------------------------


def normalise_slots(
    raw: dict[str, Any], slot_types: dict[str, dict[str, Any]], today: date
) -> tuple[dict[str, Any], dict[str, str]]:
    """Normalise every raw slot value. Returns (clean values, {slot: raw text that failed}).

    slot_types maps slot name -> {"type": ..., "values": [...]} as declared in rules.yaml.
    A value that can't be parsed is reported, not dropped silently, so the bot can re-ask
    with a hint instead of pretending it understood.
    """
    clean: dict[str, Any] = {}
    failed: dict[str, str] = {}
    for slot, value in raw.items():
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        spec = slot_types.get(slot)
        if spec is None:
            continue
        kind = spec["type"]
        if kind == "date":
            prefer = "past" if slot in _PAST_SLOTS else "future"
            d = parse_date(value, today, prefer=prefer)
            parsed: Any = d.isoformat() if d else None
        elif kind == "amount":
            parsed = parse_amount(value)
        elif kind == "bool":
            parsed = parse_bool(value)
        elif kind == "enum":
            parsed = parse_enum(slot, value, spec.get("values") or [])
        else:
            parsed = str(value).strip()
        if parsed is None:
            failed[slot] = str(value)
        else:
            clean[slot] = parsed
    return clean, failed
