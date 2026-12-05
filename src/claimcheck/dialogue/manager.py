"""Conversation manager: the single entry point used by the UI, API, CLI and tests.

One turn (Session 3, slides 13 and 23):
    receive -> load state -> understand (NLU) -> update (tracker) -> decide (orchestrator)
    -> act / respond (templates) -> save state, messages and trace
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from datetime import date
from typing import Any, Protocol

from pydantic import BaseModel, Field

from claimcheck.config import Settings
from claimcheck.dialogue import orchestrator, responses, tracker
from claimcheck.dialogue.orchestrator import ASKING_KINDS, Action
from claimcheck.dialogue.services import Domain
from claimcheck.dialogue.state import TaskState
from claimcheck.domain import checklist as cl
from claimcheck.domain.models import Checklist
from claimcheck.nlu.parser import NLU, build_nlu
from claimcheck.nlu.schema import NLUContext
from claimcheck.observability.trace import JsonlTracer, build_turn_trace


class SessionStore(Protocol):
    def load(self, session_id: str) -> TaskState | None: ...
    def save(self, state: TaskState) -> None: ...
    def append_message(self, session_id: str, turn: int, role: str, text: str) -> None: ...
    def log_trace(self, trace: dict[str, Any]) -> None: ...


class InMemoryStore:
    """Keeps everything in memory (tests, notebooks). SQLite lives in claimcheck.storage."""

    def __init__(self):
        self.states: dict[str, dict] = {}
        self.messages: list[tuple[str, int, str, str]] = []
        self.traces: list[dict[str, Any]] = []

    def load(self, session_id: str) -> TaskState | None:
        raw = self.states.get(session_id)
        return TaskState.model_validate(raw) if raw else None

    def save(self, state: TaskState) -> None:
        self.states[state.session_id] = state.model_dump(mode="json")

    def append_message(self, session_id: str, turn: int, role: str, text: str) -> None:
        self.messages.append((session_id, turn, role, text))

    def log_trace(self, trace: dict[str, Any]) -> None:
        self.traces.append(trace)


class Reply(BaseModel):
    session_id: str
    turn: int
    text: str
    step: str
    intent: str
    action: str
    checklist: Checklist | None = None
    checklist_markdown: str | None = None
    missing: list[str] = Field(default_factory=list)
    degraded: bool = False
    latency_ms: float = 0.0
    nlu: dict[str, Any] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)


class ConversationManager:
    def __init__(
        self,
        domain: Domain,
        nlu: NLU,
        store: SessionStore | None = None,
        today: Callable[[], date] | None = None,
        history_turns: int = 6,
        tracer: JsonlTracer | None = None,
        run_config: dict[str, Any] | None = None,
    ):
        self.domain = domain
        self.nlu = nlu
        self.store = store or InMemoryStore()
        self.today = today or date.today
        self.history_turns = history_turns
        self.tracer = tracer
        self.run_config = run_config or {}  # recorded in every trace (model, retriever, ...)

    @classmethod
    def from_settings(cls, settings: Settings, store: SessionStore | None = None) -> ConversationManager:
        """The app's manager: SQLite sessions and JSONL traces at the configured paths."""
        from claimcheck.storage.sqlite_store import SQLiteStore

        domain = Domain.from_dir(settings.data_dir, settings.retriever_mode, settings.embedding_model)
        nlu = build_nlu(settings, domain.engine)
        return cls(
            domain,
            nlu,
            store=store or SQLiteStore(settings.db_path),
            today=settings.today,
            history_turns=settings.llm_history_turns,
            tracer=JsonlTracer(settings.trace_path),
            run_config={
                "backend": nlu.backend_name,
                "backend_degraded": nlu.degraded,
                "retriever_mode": domain.retriever.mode,
                "llm_timeout_s": settings.llm_timeout_s,
            },
        )

    # Sessions --------------------------------------------------------------------------------

    def new_session(self) -> str:
        session_id = f"s-{uuid.uuid4().hex[:8]}"
        self.store.save(TaskState(session_id=session_id))
        return session_id

    def get_state(self, session_id: str) -> TaskState | None:
        return self.store.load(session_id)

    # The turn loop ---------------------------------------------------------------------------

    def handle(self, session_id: str, text: str) -> Reply:
        started = time.perf_counter()
        today = self.today()
        state = self.store.load(session_id) or TaskState(session_id=session_id)

        nlu = self.nlu.parse(text, self._context(state, today))
        after_nlu = time.perf_counter()
        events = tracker.apply(state, nlu, self.domain, today)
        action = orchestrator.next_action(events.state, nlu, events, self.domain, today, text)
        reply_text = responses.render(action, events.state, events, nlu, self.domain)
        new_state = _apply(events.state, action)
        new_state.degraded_mode = nlu.fallback_used or self.nlu.degraded
        new_state.remember("user", text, self.history_turns)
        new_state.remember("assistant", reply_text, self.history_turns)
        after_decide = time.perf_counter()

        self.store.save(new_state)
        self.store.append_message(session_id, new_state.turn, "user", text)
        self.store.append_message(session_id, new_state.turn, "assistant", reply_text)
        done = time.perf_counter()
        latency_ms = round((done - started) * 1000, 1)
        trace = build_turn_trace(
            session_id=session_id,
            turn=new_state.turn,
            nlu=nlu,
            actions=[a.kind for a in action.chain()],
            step=new_state.step.value,
            claim_type=new_state.claim_type,
            checklist_ready=new_state.checklist is not None,
            timings_ms={
                "nlu": round((after_nlu - started) * 1000, 1),
                "decide": round((after_decide - after_nlu) * 1000, 1),
                "store": round((done - after_decide) * 1000, 1),
                "total": latency_ms,
            },
            settings=self.run_config,
        )
        self.store.log_trace(trace)
        if self.tracer:
            self.tracer.record(trace)

        checklist = new_state.checklist
        return Reply(
            session_id=session_id,
            turn=new_state.turn,
            text=reply_text,
            step=new_state.step.value,
            intent=nlu.intent.value,
            action="+".join(a.kind for a in action.chain()),
            checklist=checklist,
            checklist_markdown=cl.export(checklist) if checklist else None,
            missing=[i.label for i in cl.missing(checklist)] if checklist else [],
            degraded=new_state.degraded_mode,
            latency_ms=latency_ms,
            nlu=nlu.model_dump(
                include={
                    "intent",
                    "slots",
                    "invalid_slots",
                    "documents_provided",
                    "about",
                    "confidence",
                    "backend",
                    "model",
                    "fallback_used",
                    "error",
                    "latency_ms",
                    "warnings",
                },
                mode="json",
            ),  # fmt: skip
            state=new_state.model_dump(mode="json", exclude={"history", "previous_checklist"}),
        )

    def _context(self, state: TaskState, today: date) -> NLUContext:
        return NLUContext(
            today=today,
            step=state.step.value,
            expected_slot=state.expected_slot,
            pending_confirmation=state.pending_confirmation is not None,
            line=state.line,
            claim_type=state.claim_type,
            known_slots=state.values(),
            checklist_doc_ids=[i.doc_id for i in state.checklist.items] if state.checklist else [],
            history=list(state.history),
        )


def _apply(state: TaskState, action: Action) -> TaskState:
    """Apply the orchestrator's decision to the state (the only place the step changes)."""
    s = state
    for a in action.chain():
        s.step = a.step
        if a.pending is not None:
            s.pending_confirmation = a.pending
        if a.eligibility is not None:
            s.eligibility = a.eligibility
        if a.checklist is not None:
            s.checklist = a.checklist
            s.previous_checklist = None
            s.checklist_stale = False
            s.flags = list(a.checklist.flags)
        s.notes_given += [n for n in a.notes if n not in s.notes_given]
    last = action.chain()[-1]
    asking = last.kind in ASKING_KINDS and last.slots_to_ask
    s.expected_slot = last.slots_to_ask[0] if asking else None
    s.asked_slots = list(last.slots_to_ask) if asking else []
    return s
