"""REST API, CLI and Gradio UI (Module 4). Rules backend, temporary SQLite files."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from claimcheck.config import DEFAULT_DATA_DIR, Settings
from claimcheck.dialogue.manager import ConversationManager
from claimcheck.dialogue.services import Domain
from claimcheck.interface import cli
from claimcheck.interface.api import MAX_MESSAGE_CHARS, create_app
from claimcheck.nlu.parser import build_nlu
from claimcheck.storage.sqlite_store import SQLiteStore


@pytest.fixture(scope="module")
def domain():
    return Domain.from_dir(DEFAULT_DATA_DIR, retriever_mode="bm25")


@pytest.fixture
def manager(domain, tmp_path):
    nlu = build_nlu(Settings(backend="rules"), domain.engine)
    return ConversationManager(
        domain, nlu, store=SQLiteStore(tmp_path / "api.db"), today=lambda: date(2026, 12, 6)
    )


@pytest.fixture
def client(manager):
    with TestClient(create_app(manager)) as c:
        yield c


# --- REST API -------------------------------------------------------------------------------


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["backend"] == "rules" and body["retriever_mode"] == "bm25"
    assert body["today"] == "2026-12-06" and body["backend_degraded"] is False


def test_full_conversation_over_http(client):
    created = client.post("/sessions")
    assert created.status_code == 201
    sid = created.json()["session_id"]
    assert "ClaimCheck" in created.json()["greeting"]

    r = client.post(f"/sessions/{sid}/messages", json={"text": "My car MOT-2026-0311 was stolen yesterday"})
    assert r.status_code == 200 and "FIR" in r.json()["text"] and r.json()["step"] == "COLLECTING"
    assert client.get(f"/sessions/{sid}/checklist").status_code == 409  # not built yet

    r = client.post(f"/sessions/{sid}/messages", json={"text": "not yet"}).json()
    assert r["turn"] == 2 and r["checklist"]["claim_type"] == "motor.theft"
    assert r["missing"][0].startswith("File a police FIR")

    view = client.get(f"/sessions/{sid}").json()
    assert view["state"]["step"] == "TRACKING_DOCS" and len(view["messages"]) == 4

    md = client.get(f"/sessions/{sid}/checklist", params={"format": "markdown"})
    assert md.headers["content-type"].startswith("text/markdown") and md.text.startswith("## Motor · Theft")
    as_json = client.get(f"/sessions/{sid}/checklist").json()
    assert as_json["checklist"]["policy_number"] == "MOT-2026-0311"


def test_unknown_session_is_404(client):
    assert client.post("/sessions/s-nope/messages", json={"text": "hi"}).status_code == 404
    assert client.get("/sessions/s-nope").status_code == 404


@pytest.mark.parametrize("payload", [{}, {"text": 5}, {"text": "x" * (MAX_MESSAGE_CHARS + 1)}])
def test_bad_requests_are_422(client, payload):
    sid = client.post("/sessions").json()["session_id"]
    assert client.post(f"/sessions/{sid}/messages", json=payload).status_code == 422


def test_openapi_docs_describe_every_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/sessions", "/sessions/{session_id}/messages", "/sessions/{session_id}"} <= set(paths)


# --- CLI ------------------------------------------------------------------------------------


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAIMCHECK_DB_PATH", str(tmp_path / "cli.db"))
    monkeypatch.setenv("CLAIMCHECK_TRACE_PATH", str(tmp_path / "cli.jsonl"))
    monkeypatch.setenv("RETRIEVER_MODE", "bm25")
    return tmp_path


def test_cli_scripted_run(cli_env, capsys):
    code = cli.main(
        [
            "--backend",
            "rules",
            "--today",
            "2026-12-06",
            "--say",
            "My car MOT-2026-0311 was stolen yesterday",
            "--say",
            "not yet",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0 and "NLU backend: rules" in out and "File the police FIR by 7 Dec 2026" in out


def test_cli_interactive_commands_and_resume(cli_env, capsys, monkeypatch):
    inputs = iter(["My car MOT-2026-0311 was stolen yesterday", "not yet", "/checklist", "/state", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    assert cli.main(["--backend", "rules", "--today", "2026-12-06"]) == 0
    out = capsys.readouterr().out
    assert "## Motor · Theft · MOT-2026-0311" in out and '"step": "TRACKING_DOCS"' in out
    sid = out.split("Resume with: claimcheck --session ")[1].split()[0]

    monkeypatch.setattr("builtins.input", lambda _prompt="": (_ for _ in ()).throw(EOFError))
    assert cli.main(["--backend", "rules", "--session", sid]) == 0
    assert f"Resuming {sid}" in capsys.readouterr().out


def test_cli_unknown_session_fails_cleanly(cli_env, capsys):
    assert cli.main(["--backend", "rules", "--session", "s-missing"]) == 1


# --- Gradio UI ------------------------------------------------------------------------------


def test_ui_builds_and_wires_its_events(manager):
    gr = pytest.importorskip("gradio")
    from claimcheck.interface.ui import build_ui

    demo = build_ui(manager)
    assert isinstance(demo, gr.Blocks)
    names = {fn.name for fn in demo.fns.values()}
    assert {"respond", "start", "resume", "set_today"} <= names


def test_ui_checklist_marks_received_documents_visibly(manager):
    pytest.importorskip("gradio")
    from claimcheck.interface.ui import _checklist_md

    sid = manager.new_session()
    manager.handle(sid, "Airline lost my bag on the way back from London on 5 Dec. TRV-2026-0077.")
    manager.handle(sid, "I have the flight e-ticket")
    panel = _checklist_md(manager.get_state(sid))
    assert "- ✅ Flight e-ticket (TRV-6.2) · **received**" in panel
    assert "- ⬜ Boarding pass (TRV-6.2)" in panel
    assert "[x]" not in panel and "[ ]" not in panel
