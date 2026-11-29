"""Mock policy database and hospital directory (synthetic data from data/)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rapidfuzz import fuzz, process

from claimcheck.domain.models import Hospital, Policy

# Tolerant input form: "mot 2026 0311", "MOT_2026_0311", "Mot–2026–0311" all normalise to
# MOT-2026-0311. The digit groups are kept as typed, so "MOT-2026-158" stays malformed and the
# user gets a format hint instead of a guess (UC3).
_LOOSE = re.compile(r"^\s*([A-Za-z]{3})\s*[-_–—\s]?\s*(\d+)\s*[-_–—\s]?\s*(\d+)\s*$")
DEFAULT_PATTERN = r"^(HLT|MOT|TRV)-\d{4}-\d{4}$"

# Words every hospital name shares. They are removed before fuzzy matching, otherwise
# "Some Unknown Hospital" scores high against "Sunrise Multispeciality Hospital".
_GENERIC = re.compile(
    r"\b(the|hosp(?:ital)?s?|clinic|nursing|home|multi-?speciality|multi-?specialty|medical|centre|center)\b"
)


def _core(name: str) -> str:
    return " ".join(_GENERIC.sub(" ", name.lower().replace("'", "")).split())


class PolicyService:
    def __init__(self, policies: list[Policy], pattern: str = DEFAULT_PATTERN):
        self._by_number = {p.policy_number: p for p in policies}
        self._pattern = re.compile(pattern)

    @classmethod
    def from_dir(cls, data_dir: Path, pattern: str = DEFAULT_PATTERN) -> PolicyService:
        raw = json.loads((data_dir / "policies.json").read_text(encoding="utf-8"))
        return cls([Policy.model_validate(p) for p in raw["policies"]], pattern)

    @staticmethod
    def normalise(raw: str) -> str:
        """Canonical spelling of a policy number; returns the input upper-cased if it can't tell."""
        m = _LOOSE.match(raw or "")
        if not m:
            return (raw or "").strip().upper()
        prefix, year, serial = m.groups()
        return f"{prefix.upper()}-{year}-{serial}"

    def validate_format(self, number: str) -> bool:
        return bool(self._pattern.match(self.normalise(number)))

    def lookup(self, number: str) -> Policy | None:
        return self._by_number.get(self.normalise(number))

    def all(self) -> list[Policy]:
        return list(self._by_number.values())


class HospitalDirectory:
    """Finds a hospital from what the user typed ("Sunrise", "city care clinic")."""

    def __init__(self, hospitals: list[Hospital], min_score: int = 85):
        self.hospitals = hospitals
        self.min_score = min_score
        self._choices: dict[str, Hospital] = {}
        for h in hospitals:
            for name in [h.name, *h.aliases]:
                self._choices.setdefault(_core(name), h)

    @classmethod
    def from_dir(cls, data_dir: Path) -> HospitalDirectory:
        raw = json.loads((data_dir / "network_hospitals.json").read_text(encoding="utf-8"))
        return cls([Hospital.model_validate(h) for h in raw["hospitals"]])

    def find(self, name: str | None) -> Hospital | None:
        if not name or not name.strip():
            return None
        query = _core(name)
        if not query:
            return None
        if query in self._choices:
            return self._choices[query]
        best = process.extractOne(query, list(self._choices), scorer=fuzz.ratio)
        if best and best[1] >= self.min_score:
            return self._choices[best[0]]
        return None

    def network(self) -> list[Hospital]:
        return [h for h in self.hospitals if h.network]
