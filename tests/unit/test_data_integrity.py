"""Cross-checks the synthetic data files against each other.

The rules engine, retriever and NLU all trust these files, so a typo here (a document id
that doesn't exist, a clause that isn't in the wording) would surface as a confusing bug
later. These tests catch it at the source.
"""

import json
import re
from datetime import date

import pytest
import yaml

from claimcheck.config import DEFAULT_DATA_DIR as DATA

CLAUSE_HEADING = re.compile(r"^### ([A-Z]{3}-\d+\.\d+) (.+)$", re.MULTILINE)


@pytest.fixture(scope="module")
def rules():
    return yaml.safe_load((DATA / "rules.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def policies():
    return json.loads((DATA / "policies.json").read_text(encoding="utf-8"))["policies"]


@pytest.fixture(scope="module")
def hospitals():
    return json.loads((DATA / "network_hospitals.json").read_text(encoding="utf-8"))["hospitals"]


@pytest.fixture(scope="module")
def clauses():
    found = {}
    for path in sorted((DATA / "policy_wording").glob("*.md")):
        for cid, _title in CLAUSE_HEADING.findall(path.read_text(encoding="utf-8")):
            assert cid not in found, f"duplicate clause {cid}"
            found[cid] = path.stem
    return found


def _condition_slots(cond):
    return list(cond.keys())


def _referenced_clauses(rules):
    refs = [c["clause"] for c in rules["covers"].values()]
    refs += [d["clause"] for d in rules["documents"].values() if "clause" in d]
    for ct in rules["claim_types"].values():
        refs.append(ct["clause"])
        refs.append(ct["documents"]["clause"])
        refs += [chk["clause"] for chk in ct.get("checks", [])]
        refs += [dl["clause"] for dl in ct.get("deadlines", [])]
        if "intimation" in ct:
            refs.append(ct["intimation"]["clause"])
    return refs


def test_wording_has_about_thirty_clauses_across_three_lines(clauses):
    assert 30 <= len(clauses) <= 45
    assert set(clauses.values()) == {"health", "motor", "travel"}


def test_every_referenced_clause_exists_in_the_wording(rules, clauses):
    missing = sorted(set(_referenced_clauses(rules)) - set(clauses))
    assert not missing, f"clauses cited in rules.yaml but absent from policy wording: {missing}"


def test_three_claim_types_per_line(rules):
    by_line = {}
    for ct_id, ct in rules["claim_types"].items():
        assert ct_id.split(".")[0] == ct["line"]
        by_line.setdefault(ct["line"], []).append(ct_id)
    assert {k: len(v) for k, v in by_line.items()} == {"health": 3, "motor": 3, "travel": 3}


def test_claim_types_only_reference_known_slots_documents_and_covers(rules):
    slots, docs, covers = rules["slots"], rules["documents"], rules["covers"]
    for ct_id, ct in rules["claim_types"].items():
        for s in ct["ask_for"]:
            assert s in slots, f"{ct_id}: unknown slot {s}"
        for cov in ct["requires_cover"]:
            assert f"{ct['line']}.{cov}" in covers, f"{ct_id}: unknown cover {cov}"
        d = ct["documents"]
        doc_ids = list(d["always"]) + list(d.get("optional", [])) + list(d.get("final_stage", []))
        for rule in d.get("when", []):
            doc_ids += rule["add"]
            for s in _condition_slots(rule["if"]):
                assert s in ct["ask_for"], f"{ct_id}: condition on {s}, which is never asked"
        for doc in doc_ids:
            assert doc in docs, f"{ct_id}: unknown document {doc}"
        for chk in ct.get("checks", []):
            slot = chk.get("date_slot") or chk.get("slot")
            assert slot in ct["ask_for"], f"{ct_id}: check on {slot}, which is never asked"
            if "alternative" in chk:
                assert chk["alternative"] in rules["claim_types"]
        for dl in ct.get("deadlines", []):
            assert dl["from"] in ct["ask_for"], f"{ct_id}: deadline from {dl['from']}, which is never asked"


def test_enum_conditions_use_declared_values(rules):
    for ct_id, ct in rules["claim_types"].items():
        for rule in ct["documents"].get("when", []):
            for slot, expected in rule["if"].items():
                spec = rules["slots"][slot]
                if spec["type"] == "enum":
                    assert expected in spec["values"], f"{ct_id}: {slot}={expected}"
                if spec["type"] == "bool":
                    assert isinstance(expected, bool), f"{ct_id}: {slot} needs true/false"


def test_every_policy_is_well_formed(rules, policies):
    pattern = re.compile(rules["meta"]["policy_number_pattern"])
    numbers = [p["policy_number"] for p in policies]
    assert len(numbers) == len(set(numbers)), "duplicate policy numbers"
    assert 12 <= len(policies) <= 20
    for p in policies:
        no = p["policy_number"]
        assert pattern.match(no), no
        assert no.startswith(rules["lines"][p["line"]]["prefix"] + "-"), no
        assert f"{p['line']}.{p['cover']}" in rules["covers"], no
        assert p["status"] in ("active", "expired", "cancelled"), no
        assert date.fromisoformat(p["start_date"]) < date.fromisoformat(p["end_date"]), no
        if p["line"] == "travel":
            assert p["trip"]["start_date"] <= p["trip"]["end_date"], no
        if p["line"] == "motor":
            assert "registration" in p["vehicle"], no
        if p["status"] == "cancelled":
            assert "cancelled_on" in p, no


def test_policies_cover_the_behaviours_the_use_cases_need(policies):
    by_no = {p["policy_number"]: p for p in policies}
    assert by_no["HLT-2026-0042"]["status"] == "active"  # UC1, UC5
    assert by_no["MOT-2026-0311"]["cover"] == "comprehensive"  # UC2
    assert by_no["MOT-2026-0158"]["cover"] == "third_party_only"  # UC3
    assert by_no["TRV-2026-0077"]["trip"] == {  # UC4
        "destination": "Thailand",
        "start_date": "2026-12-01",
        "end_date": "2026-12-15",
    }
    assert any(p["status"] == "expired" for p in policies)


def test_hospital_list_has_network_and_non_network_entries(hospitals):
    names = {h["name"] for h in hospitals}
    assert len(names) == len(hospitals)
    assert "Sunrise Multispeciality Hospital" in names  # UC1: network
    city_care = next(h for h in hospitals if h["name"] == "City Care Clinic")
    assert city_care["network"] is False  # UC5: non-network
    assert sum(h["network"] for h in hospitals) >= 8
