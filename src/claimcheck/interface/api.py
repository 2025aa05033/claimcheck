"""REST API (FastAPI). Run:  uvicorn claimcheck.interface.api:app  -> docs at /docs

    POST /sessions                      start a conversation           -> {session_id, reply}
    POST /sessions/{id}/messages        send one user message          -> Reply
    GET  /sessions/{id}                 task state and transcript
    GET  /sessions/{id}/checklist       checklist as JSON or Markdown
    GET  /health                        backend, model, retriever, degraded?

The manager (and the LLM, if configured) is created once at start-up, not per request.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from claimcheck import __version__
from claimcheck.config import get_settings
from claimcheck.dialogue.manager import ConversationManager, Reply
from claimcheck.dialogue.responses import GREETING
from claimcheck.domain import checklist as cl
from claimcheck.observability.trace import configure_logging

MAX_MESSAGE_CHARS = 2000


class MessageIn(BaseModel):
    text: str = Field(
        ..., max_length=MAX_MESSAGE_CHARS, examples=["My car MOT-2026-0311 was stolen yesterday"]
    )


class SessionOut(BaseModel):
    session_id: str
    greeting: str


class SessionView(BaseModel):
    session_id: str
    state: dict[str, Any]
    messages: list[dict[str, Any]]


def create_app(manager: ConversationManager | None = None) -> FastAPI:
    """Build the app. Tests pass their own manager; the server builds one from .env settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "manager", None) is None:
            settings = get_settings()
            configure_logging(settings.log_level)
            app.state.manager = ConversationManager.from_settings(settings)
        yield

    app = FastAPI(
        title="ClaimCheck API",
        version=__version__,
        description=(
            "Conversational insurance claim checklist assistant "
            "(synthetic data; Group 23 Assurance is fictional)."
        ),
        lifespan=lifespan,
    )
    app.state.manager = manager

    def mgr() -> ConversationManager:
        return app.state.manager

    def require_session(session_id: str):
        state = mgr().get_state(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"unknown session {session_id!r}")
        return state

    @app.get("/health")
    def health() -> dict[str, Any]:
        m = mgr()
        return {
            "status": "ok",
            "version": __version__,
            "backend": m.nlu.backend_name,
            "model": getattr(m.nlu.backend, "model", None),
            "backend_degraded": m.nlu.degraded,
            "backend_error": m.nlu.startup_error,
            "retriever_mode": m.domain.retriever.mode,
            "today": m.today().isoformat(),
        }

    @app.post("/sessions", status_code=201)
    def create_session() -> SessionOut:
        return SessionOut(session_id=mgr().new_session(), greeting=GREETING)

    @app.post("/sessions/{session_id}/messages")
    def send_message(session_id: str, message: MessageIn) -> Reply:
        require_session(session_id)
        return mgr().handle(session_id, message.text)

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> SessionView:
        state = require_session(session_id)
        store = mgr().store
        messages = store.messages(session_id) if hasattr(store, "messages") else []
        return SessionView(
            session_id=session_id,
            state=state.model_dump(mode="json", exclude={"history", "previous_checklist"}),
            messages=messages,
        )

    @app.get("/sessions/{session_id}/checklist", response_model=None)
    def get_checklist(session_id: str, format: Literal["json", "markdown"] = Query("json")):
        state = require_session(session_id)
        if state.checklist is None:
            raise HTTPException(
                status_code=409, detail="no checklist yet: the claim details are still being collected"
            )
        if format == "markdown":
            return PlainTextResponse(cl.export(state.checklist, "markdown"), media_type="text/markdown")
        return {
            "checklist": state.checklist.model_dump(mode="json"),
            "missing": [i.label for i in cl.missing(state.checklist)],
        }

    return app


app = create_app()
