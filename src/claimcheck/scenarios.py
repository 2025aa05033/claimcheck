"""Scripted conversation replays: load a scenario (YAML), run it through the real
ConversationManager, and compare expected with actual after every turn and at the end.

Used by the pytest suite (tests/test_scenarios.py), by scripts/run_scenarios.py (the
expected-vs-actual evidence and transcripts for the report) and by the end-to-end evaluation.

Scenario format (see tests/scenarios/*.yaml):

    id: S1
    name: UC1 cashless hospitalisation
    today: 2026-12-06            # frozen date for this conversation
    backend: rules               # optional: rules | hf | openai_compat | fake_timeout | fake_invalid_json
    turns:
      - user: "..."
        expect: {step: COLLECTING, reply_contains: [...], slots: {...}, ...}
    final:
      claim_type: health.cashless
      checklist: [pre_auth_form, ...]   # required documents, exact set
      deadlines: {pre_auth: 2026-12-12}
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from claimcheck.dialogue.manager import ConversationManager, InMemoryStore, Reply
from claimcheck.dialogue.services import Domain
from claimcheck.domain import checklist as cl
from claimcheck.nlu.backends.base import BackendTimeout, LLMResponse
from claimcheck.nlu.parser import NLU

TURN_KEYS = {
    "step", "action", "intent", "expected_slot", "reply_contains", "reply_not_contains", "slots",
    "checklist_present", "provided", "degraded", "fallback_used", "invalid",
}  # fmt: skip
FINAL_KEYS = {
    "step", "claim_type", "checklist", "first_item", "optional", "final_stage", "missing", "deadlines",
    "corrections", "slots", "flags", "max_turns_to_checklist", "never_asks_again", "no_checklist", "declined",
}  # fmt: skip


@dataclass
class Check:
    where: str  # "turn 2" or "final"
    name: str
    expected: Any
    actual: Any
    passed: bool


@dataclass
class ScenarioResult:
    id: str
    name: str
    backend: str
    checks: list[Check] = field(default_factory=list)
    transcript: list[tuple[str, str]] = field(default_factory=list)  # (role, text)
    replies: list[Reply] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    @property
    def turns_to_checklist(self) -> int | None:
        return next((r.turn for r in self.replies if r.checklist is not None), None)


def load_scenarios(*paths: Path) -> list[dict[str, Any]]:
    """Load every scenario from the given YAML files or directories (sorted by file name)."""
    files: list[Path] = []
    for p in paths:
        files += sorted(p.glob("*.yaml")) if p.is_dir() else [p]
    scenarios = []
    for f in files:
        doc = yaml.safe_load(f.read_text(encoding="utf-8"))
        for sc in doc if isinstance(doc, list) else [doc]:
            sc.setdefault("source", f.name)
            _validate(sc)
            scenarios.append(sc)
    return scenarios


def _validate(sc: dict[str, Any]) -> None:
    for key in ("id", "name", "turns"):
        if key not in sc:
            raise ValueError(f"scenario in {sc.get('source')} has no {key!r}")
    for i, turn in enumerate(sc["turns"], 1):
        unknown = set(turn.get("expect", {})) - TURN_KEYS
        if unknown:
            raise ValueError(f"{sc['id']} turn {i}: unknown expectations {sorted(unknown)}")
    unknown = set(sc.get("final", {})) - FINAL_KEYS
    if unknown:
        raise ValueError(f"{sc['id']} final: unknown expectations {sorted(unknown)}")


# --- Fake LLM backends for the negative tests (N4) -----------------------------------------


class _TimeoutBackend:
    name, model = "fake_timeout", "fake-llm (always times out)"

    def complete_json(self, messages, schema, timeout):
        raise BackendTimeout(f"no reply within {timeout:.0f}s")


class _InvalidJsonBackend:
    name, model = "fake_invalid_json", "fake-llm (broken JSON)"

    def complete_json(self, messages, schema, timeout):
        return LLMResponse(text='Sure! {"intent": "provide_info", "slots": {', latency_ms=1.0)


FAKE_BACKENDS = {"fake_timeout": _TimeoutBackend, "fake_invalid_json": _InvalidJsonBackend}


# --- Running --------------------------------------------------------------------------------


def run_scenario(scenario: dict[str, Any], domain: Domain, nlu: NLU) -> ScenarioResult:
    """Replay one scenario. `nlu` is used unless the scenario names a fake backend."""
    backend_name = scenario.get("backend")
    if backend_name in FAKE_BACKENDS:
        nlu = NLU(domain.engine, backend=FAKE_BACKENDS[backend_name]())
    today = scenario.get("today", date.today())
    today = today if isinstance(today, date) else date.fromisoformat(str(today))
    manager = ConversationManager(domain, nlu, store=InMemoryStore(), today=lambda: today)
    result = ScenarioResult(
        id=scenario["id"], name=scenario["name"], backend=backend_name or nlu.backend_name
    )
    started = time.perf_counter()
    try:
        sid = manager.new_session()
        for i, turn in enumerate(scenario["turns"], 1):
            reply = manager.handle(sid, turn["user"])
            result.replies.append(reply)
            result.transcript += [("user", turn["user"]), ("assistant", reply.text)]
            result.checks += _check_turn(f"turn {i}", turn.get("expect", {}), reply, manager, sid)
        result.checks += _check_final(scenario.get("final", {}), result, manager, sid)
    except Exception as exc:  # a crash is a failed scenario, not a crashed test run
        result.error = f"{type(exc).__name__}: {exc}"
    result.seconds = round(time.perf_counter() - started, 3)
    return result


def _check_turn(
    where: str, expect: dict, reply: Reply, manager: ConversationManager, sid: str
) -> list[Check]:
    state = manager.get_state(sid)
    values = state.values()
    checks: list[Check] = []

    def add(name, expected, actual, passed):
        checks.append(Check(where, name, expected, actual, bool(passed)))

    if "step" in expect:
        add("step", expect["step"], reply.step, reply.step == expect["step"])
    if "action" in expect:
        add("action", expect["action"], reply.action, expect["action"] in reply.action.split("+"))
    if "intent" in expect:
        add("intent", expect["intent"], reply.intent, reply.intent == expect["intent"])
    if "expected_slot" in expect:
        add(
            "bot asks for",
            expect["expected_slot"],
            state.expected_slot,
            state.expected_slot == expect["expected_slot"],
        )
    for phrase in expect.get("reply_contains", []):
        add("reply contains", phrase, _snippet(reply.text, phrase), phrase.lower() in reply.text.lower())
    for phrase in expect.get("reply_not_contains", []):
        absent = phrase.lower() not in reply.text.lower()
        add("reply does not contain", phrase, "absent" if absent else "present", absent)
    for slot, value in expect.get("slots", {}).items():
        actual = values.get(slot)
        add(f"slot {slot}", value, actual, _same(actual, value))
    for slot in expect.get("invalid", []):
        status = state.slots.get(slot).status if slot in state.slots else None
        add(f"slot {slot} invalid", "invalid", status, status == "invalid")
    if "checklist_present" in expect:
        add("checklist present", expect["checklist_present"], reply.checklist is not None,
            (reply.checklist is not None) == expect["checklist_present"])  # fmt: skip
    if "provided" in expect:
        actual = sorted(i.doc_id for i in reply.checklist.items if i.provided) if reply.checklist else []
        add("documents provided", sorted(expect["provided"]), actual, actual == sorted(expect["provided"]))
    if "degraded" in expect:
        add("reduced mode", expect["degraded"], reply.degraded, reply.degraded == expect["degraded"])
    if "fallback_used" in expect:
        actual = bool(reply.nlu.get("fallback_used"))
        add("LLM fallback used", expect["fallback_used"], actual, actual == expect["fallback_used"])
    return checks


def _check_final(expect: dict, result: ScenarioResult, manager: ConversationManager, sid: str) -> list[Check]:
    state = manager.get_state(sid)
    c = state.checklist
    checks: list[Check] = []

    def add(name, expected, actual, passed):
        checks.append(Check("final", name, expected, actual, bool(passed)))

    if "step" in expect:
        add("final step", expect["step"], state.step.value, state.step.value == expect["step"])
    if "claim_type" in expect:
        add("claim type", expect["claim_type"], state.claim_type, state.claim_type == expect["claim_type"])
    if expect.get("no_checklist"):
        add("no checklist", True, c is None, c is None)

    def ids(stage):
        return sorted(i.doc_id for i in c.items if i.stage == stage) if c else None

    if "checklist" in expect:
        add(
            "checklist (exact set)",
            sorted(expect["checklist"]),
            ids("required"),
            ids("required") == sorted(expect["checklist"]),
        )
    if "first_item" in expect:
        actual = c.items[0].doc_id if c and c.items else None
        add("first checklist item", expect["first_item"], actual, actual == expect["first_item"])
    if "optional" in expect:
        add(
            "optional documents",
            sorted(expect["optional"]),
            ids("optional"),
            ids("optional") == sorted(expect["optional"]),
        )
    if "final_stage" in expect:
        add(
            "final-stage documents",
            sorted(expect["final_stage"]),
            ids("final"),
            ids("final") == sorted(expect["final_stage"]),
        )
    if "missing" in expect:
        actual = sorted(i.doc_id for i in cl.missing(c)) if c else None
        add("still missing", sorted(expect["missing"]), actual, actual == sorted(expect["missing"]))
    for dl_id, due in expect.get("deadlines", {}).items():
        actual = next((d.due.isoformat() for d in c.deadlines if d.id == dl_id), None) if c else None
        add(f"deadline {dl_id}", str(due), actual, actual == str(due))
    if "corrections" in expect:
        actual = [{"slot": x.slot, "old": x.old, "new": x.new} for x in state.corrections]
        wanted = [{k: v for k, v in x.items()} for x in expect["corrections"]]
        add("corrections logged", wanted, actual, all(any(_same_dict(w, a) for a in actual) for w in wanted))
    for slot, value in expect.get("slots", {}).items():
        actual = state.values().get(slot)
        add(f"final slot {slot}", value, actual, _same(actual, value))
    if "flags" in expect:
        actual = sorted(f.code for f in c.flags) if c else []
        add("flags", sorted(expect["flags"]), actual, actual == sorted(expect["flags"]))
    if "declined" in expect:
        add("declined proposals", expect["declined"], state.declined, state.declined == expect["declined"])
    if "max_turns_to_checklist" in expect:
        n = result.turns_to_checklist
        add("bot turns until checklist", f"<= {expect['max_turns_to_checklist']}", n,
            n is not None and n <= expect["max_turns_to_checklist"])  # fmt: skip
    for slot in expect.get("never_asks_again", []):
        question = manager.domain.engine.slot_spec(slot).ask.split("?")[0] + "?"  # not the example
        asked_turns = [r.turn for r in result.replies[1:] if question in r.text]
        add(f"never asks for {slot} again", [], asked_turns, not asked_turns)
    return checks


def _same(actual: Any, expected: Any) -> bool:
    if isinstance(expected, date):
        expected = expected.isoformat()
    return actual == expected


def _same_dict(wanted: dict, actual: dict) -> bool:
    return all(_same(actual.get(k), v) for k, v in wanted.items())


def _snippet(text: str, phrase: str, width: int = 60) -> str:
    i = text.lower().find(phrase.lower())
    if i < 0:
        return "(not found) " + text[:width].replace("\n", " ") + "…"
    return text[max(0, i - 10) : i + len(phrase) + 10].replace("\n", " ")
