"""Small, deterministic formatters for dates and rupee amounts used in user-facing text."""

from __future__ import annotations

from datetime import date


def as_date(value: date | str) -> date:
    """Accept a date or an ISO string (the form dates take in the JSON task state)."""
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def fmt_date(value: date | str) -> str:
    """12 Dec 2026"""
    d = as_date(value)
    return f"{d.day} {d.strftime('%b %Y')}"


def fmt_inr(amount: float | int) -> str:
    """Indian digit grouping: 145000 -> ₹1,45,000; 12500000 -> ₹1,25,00,000."""
    rupees = round(float(amount))
    sign, digits = ("-", str(-rupees)) if rupees < 0 else ("", str(rupees))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        groups.insert(0, head)
        digits = ",".join(groups) + "," + tail
    return f"{sign}₹{digits}"
