"""SQLite persistence and per-turn tracing (Module 4)."""

import threading
from datetime import date

import pytest

from claimcheck.config import DEFAULT_DATA_DIR, Settings
from claimcheck.dialogue.manager import ConversationManager
from claimcheck.dialogue.services import Domain
from claimcheck.dialogue.state import SlotValue, Step, TaskState
from claimcheck.nlu.parser import build_nlu
from claimcheck.observability.trace import JsonlTracer, read_jsonl
from claimcheck.storage.sqlite_store import SQLiteStore

DEC6 = date(2026, 12, 6)


@pytest.fixture(scope="module")
def domain():
    return Domain.from_dir(DEFAULT_DATA_DIR, retriever_mode="bm25")


@pytest.fixture(scope="module")
def nlu(domain):
    return build_nlu(Settings(backend="rules"), domain.engine)


def manager(domain, nlu, db, traces=None):
    return ConversationManager(
        domain, nlu, store=SQLiteStore(db), today=lambda: DEC6, tracer=JsonlTracer(traces) if traces else None
    )


def test_state_round_trips_through_sqlite(tmp_path):
    store = SQLiteStore(tmp_path / "c.db")
    state = TaskState(session_id="s-1", turn=3, step=Step.COLLECTING, expected_slot="incident_date")
    state.slots["policy_number"] = SlotValue(value="MOT-2026-0311", status="verified", turn=1)
    state.remember("user", "hello")
    store.save(state)
    assert store.load("s-1") == state
    assert store.load("nope") is None and not store.exists("nope") and store.exists("s-1")


def test_save_overwrites_the_same_session(tmp_path):
    store = SQLiteStore(tmp_path / "c.db")
    store.save(TaskState(session_id="s-1", turn=1))
    store.save(TaskState(session_id="s-1", turn=2))
    assert store.load("s-1").turn == 2 and len(store.list_sessions()) == 1


def test_conversation_resumes_after_a_restart(tmp_path, domain, nlu):
    db = tmp_path / "claimcheck.db"
    first = manager(domain, nlu, db)
    sid = first.new_session()
    first.handle(sid, "My car MOT-2026-0311 was stolen yesterday")
    del first  # the process "restarts"
    second = manager(domain, nlu, db)  # new manager, new store object, same file
    r = second.handle(sid, "not yet")
    assert r.turn == 2 and r.checklist.items[0].doc_id == "file_fir_first"
    assert [m["role"] for m in second.store.messages(sid)] == ["user", "assistant", "user", "assistant"]


def test_messages_traces_and_session_list(tmp_path, domain, nlu):
    m = manager(domain, nlu, tmp_path / "c.db", traces=tmp_path / "traces.jsonl")
    sid = m.new_session()
    m.handle(sid, "My car MOT-2026-0311 was stolen yesterday")
    m.handle(sid, "not yet")
    store = m.store
    msgs = store.messages(sid)
    assert msgs[0] == {
        **msgs[0],
        "turn": 1,
        "role": "user",
        "text": "My car MOT-2026-0311 was stolen yesterday",
    }
    traces = store.traces(sid)
    assert [t["turn"] for t in traces] == [1, 2]
    t = traces[-1]
    assert t["gen_ai.system"] == "rules" and t["claimcheck.checklist_ready"] is True
    assert t["claimcheck.nlu.intent"] == "provide_info" and t["claimcheck.claim_type"] == "motor.theft"
    timing = {k: t[f"claimcheck.latency.{k}_ms"] for k in ("nlu", "decide", "store")}
    assert all(v >= 0 for v in timing.values()) and t["claimcheck.turn_latency_ms"] > 0
    (listed,) = store.list_sessions()
    assert listed["session_id"] == sid and listed["turns"] == 2
    # The JSONL file has the same records, one per line.
    assert [r["trace_id"] for r in read_jsonl(tmp_path / "traces.jsonl")] == [x["trace_id"] for x in traces]


def test_transcript_is_markdown(tmp_path, domain, nlu):
    m = manager(domain, nlu, tmp_path / "c.db")
    sid = m.new_session()
    m.handle(sid, "My car MOT-2026-0311 was stolen yesterday")
    md = m.store.transcript(sid, title="UC2")
    assert md.startswith("# UC2") and "**User** (turn 1):" in md and "**ClaimCheck** (turn 1):" in md


def test_traces_record_the_run_configuration(tmp_path, domain, nlu):
    m = ConversationManager(
        domain, nlu, store=SQLiteStore(tmp_path / "c.db"), today=lambda: DEC6, run_config={"backend": "rules"}
    )
    sid = m.new_session()
    m.handle(sid, "hi")
    assert m.store.traces(sid)[0]["claimcheck.config.backend"] == "rules"


def test_concurrent_sessions_do_not_interfere(tmp_path, domain, nlu):
    m = manager(domain, nlu, tmp_path / "c.db")
    sids = [m.new_session() for _ in range(4)]
    errors = []

    def talk(sid):
        try:
            m.handle(sid, "My car MOT-2026-0311 was stolen yesterday")
            m.handle(sid, "not yet")
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=talk, args=(s,)) for s in sids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert all(m.store.load(s).turn == 2 for s in sids)
    assert len(m.store.traces()) == 8


def test_from_settings_uses_sqlite_and_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAIMCHECK_DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("CLAIMCHECK_TRACE_PATH", str(tmp_path / "app.jsonl"))
    monkeypatch.setenv("CLAIMCHECK_BACKEND", "rules")
    monkeypatch.setenv("RETRIEVER_MODE", "bm25")
    monkeypatch.setenv("CLAIMCHECK_TODAY", "2026-12-06")
    m = ConversationManager.from_settings(Settings.from_env())
    sid = m.new_session()
    m.handle(sid, "hello")
    assert (tmp_path / "app.db").exists() and len(read_jsonl(tmp_path / "app.jsonl")) == 1
    assert m.run_config["backend"] == "rules" and m.run_config["retriever_mode"] == "bm25"
