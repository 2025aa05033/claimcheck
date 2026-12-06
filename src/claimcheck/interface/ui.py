"""Gradio web UI: chat on the left, the live checklist and task state on the right.

Run:  python -m claimcheck.interface.ui [--backend hf] [--share]
In Jupyter (Prayogshala):
    from claimcheck.interface.ui import build_ui, launch_kwargs
    demo = build_ui(manager); demo.launch(inline=True, **launch_kwargs())

The right-hand panel shows what the bot knows after every turn (slots, step, corrections,
what it understood), which makes the dialogue state visible for the demo video.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date
from typing import Any

import gradio as gr

from claimcheck.config import Settings
from claimcheck.dialogue.manager import ConversationManager, Reply
from claimcheck.dialogue.responses import GREETING
from claimcheck.domain import checklist as cl
from claimcheck.observability.trace import configure_logging

EXAMPLES = [
    "My father is getting knee surgery at Sunrise Multispeciality next week. Policy HLT-2026-0042.",
    "I want to claim for my car, MOT-2026-0311. It got hit yesterday.",
    "My bike was stolen. Policy MOT-2026-158.",
    "Airline lost my bag on the way back from Bangkok on 10 Dec. TRV-2026-0077.",
    "Can I get cashless at City Care Clinic? Policy HLT-2026-0042.",
]
NO_CHECKLIST = "_No checklist yet. It appears here as soon as the details are collected._"

# A generic logo for the fictional insurer: a shield with a tick.
LOGO_SVG = """<svg class="cc-logo" viewBox="0 0 48 48" aria-hidden="true">
<path d="M24 3 42 9.5V22c0 11-7.6 19.4-18 23C13.6 41.4 6 33 6 22V9.5Z" fill="#fff"/>
<path d="M24 7.5 38 12.6V22c0 8.8-5.8 15.6-14 18.7V7.5Z" fill="#ccfbf1"/>
<path d="m15.5 23.5 6 6 11-12" fill="none" stroke="#0f766e" stroke-width="4"
 stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""
BANNER = f"""<div class="cc-banner">
{LOGO_SVG}
<div>
<div class="cc-title">ClaimCheck</div>
<div class="cc-sub">Insurance claim checklist assistant · Group 23 Assurance · BITS AIMLCZG521</div>
</div>
</div>"""

CSS = """
.cc-banner { display: flex; align-items: center; gap: 18px; padding: 18px 26px;
  border-radius: 14px; color: #fff;
  background: linear-gradient(120deg, #134e4a 0%, #0f766e 55%, #14b8a6 100%);
  box-shadow: 0 4px 14px rgba(15, 118, 110, 0.25); }
.cc-logo { width: 56px; height: 56px; flex: none; }
.cc-banner .cc-title { color: #fff !important; font-size: 2em; font-weight: 700;
  letter-spacing: 0.01em; line-height: 1.1; }
.cc-banner .cc-sub { color: #e6fffa !important; font-size: 0.95em; margin-top: 4px; }
#disclaimer { font-size: 0.85em; opacity: 0.8; }
#status { font-family: ui-monospace, monospace; font-size: 0.8em; }
"""


def _state_view(state) -> dict[str, Any]:
    """The task state, trimmed to what's worth watching during a conversation."""
    if state is None:
        return {}
    return {
        "session_id": state.session_id,
        "turn": state.turn,
        "step": state.step.value,
        "expected_slot": state.expected_slot,
        "slots": {k: {"value": v.value, "status": v.status} for k, v in state.slots.items()},
        "policy": state.policy,
        "pending_confirmation": state.pending_confirmation.model_dump()
        if state.pending_confirmation
        else None,
        "corrections": [c.model_dump() for c in state.corrections],
        "documents_reported": state.docs_reported,
        "flags": [f.message for f in state.flags],
        "degraded_mode": state.degraded_mode,
    }


def _turn_view(reply: Reply | None) -> dict[str, Any]:
    if reply is None:
        return {}
    n = reply.nlu
    return {
        "intent": n.get("intent"),
        "understood_slots": n.get("slots"),
        "documents_provided": n.get("documents_provided"),
        "backend": n.get("backend"),
        "model": n.get("model"),
        "fallback_used": n.get("fallback_used"),
        "nlu_warnings": n.get("warnings"),
        "action": reply.action,
        "step": reply.step,
        "turn_latency_ms": reply.latency_ms,
    }


def _checklist_md(state) -> str:
    """The checklist for the side panel. Received items get a visible ✅ instead of a Markdown
    checkbox: Gradio's light theme draws a ticked checkbox the same as an empty one."""
    if state is None or state.checklist is None:
        return NO_CHECKLIST
    lines = []
    for line in cl.export(state.checklist, "markdown").splitlines():
        if line.startswith("- [x] "):
            line = f"- ✅ {line[6:]} · **received**"
        elif line.startswith("- [ ] "):
            line = f"- ⬜ {line[6:]}"
        lines.append(line)
    return "\n".join(lines)


def build_ui(manager: ConversationManager) -> gr.Blocks:
    m = manager

    def status_line() -> str:
        backend = m.nlu.backend_name
        model = getattr(m.nlu.backend, "model", None)
        degraded = " · DEGRADED (LLM unavailable, rules backend)" if m.nlu.degraded else ""
        return (
            f"NLU: {backend}{' · ' + model if model else ''} · retrieval: {m.domain.retriever.mode} · "
            f"today: {m.today().isoformat()}{degraded}"
        )

    def start():
        sid = m.new_session()
        history = [{"role": "assistant", "content": GREETING}]
        return sid, history, NO_CHECKLIST, _state_view(m.get_state(sid)), {}, sid, status_line()

    def respond(text: str, history: list, sid: str):
        text = (text or "").strip()
        if not text:
            return gr.update(), history, gr.update(), gr.update(), gr.update(), sid
        if not sid or m.get_state(sid) is None:
            sid = m.new_session()
        reply = m.handle(sid, text)
        history = [*history, {"role": "user", "content": text}, {"role": "assistant", "content": reply.text}]
        state = m.get_state(sid)
        return "", history, _checklist_md(state), _state_view(state), _turn_view(reply), sid

    def resume(sid: str):
        sid = (sid or "").strip()
        state = m.get_state(sid) if sid else None
        if state is None:
            raise gr.Error(f"No saved conversation {sid!r}.")
        store = m.store
        messages = store.messages(sid) if hasattr(store, "messages") else []
        history = [{"role": "assistant", "content": GREETING}] + [
            {"role": msg["role"], "content": msg["text"]} for msg in messages
        ]
        return sid, history, _checklist_md(state), _state_view(state), {}, sid

    def set_today(value: str):
        value = (value or "").strip()
        try:
            fixed = date.fromisoformat(value) if value else None
        except ValueError as exc:
            raise gr.Error("Use the form YYYY-MM-DD, or leave it empty for the real date.") from exc
        m.today = (lambda: fixed) if fixed else date.today
        return status_line()

    with gr.Blocks(title="ClaimCheck") as demo:
        session = gr.State("")
        gr.HTML(BANNER)
        gr.Markdown(
            "All policies, people and rules are **synthetic**; Group 23 Assurance is fictional. "
            "Nothing here is real insurance advice.",
            elem_id="disclaimer",
        )
        with gr.Row():
            with gr.Column(scale=7):  # chat 70%, state panel 30%
                chat = gr.Chatbot(label="Conversation", height=560)
                with gr.Row():
                    box = gr.Textbox(
                        placeholder="Describe what happened and give your policy number…",
                        show_label=False,
                        scale=5,
                        autofocus=True,
                    )
                    send = gr.Button("Send", variant="primary", scale=1)
                gr.Examples(EXAMPLES, inputs=box, label="Try a use case")
                with gr.Row():
                    new = gr.Button("New conversation")
                    session_label = gr.Textbox(label="Session id", interactive=False, scale=2)
            with gr.Column(scale=3, min_width=280):
                with gr.Tab("Checklist"):
                    checklist = gr.Markdown(NO_CHECKLIST)
                with gr.Tab("Task state"):
                    state_json = gr.JSON(label="What the bot knows")
                with gr.Tab("Last turn"):
                    turn_json = gr.JSON(label="How the last message was understood")
                with gr.Accordion("Resume a saved conversation", open=False):
                    resume_id = gr.Textbox(label="Session id", placeholder="s-1a2b3c4d")
                    resume_btn = gr.Button("Resume")
                with gr.Accordion("Demo settings", open=False):
                    today_box = gr.Textbox(
                        label="Treat this date as today (YYYY-MM-DD)", placeholder="2026-12-06"
                    )
                    today_btn = gr.Button("Apply")
        status = gr.Markdown(elem_id="status")

        outputs = [box, chat, checklist, state_json, turn_json, session]
        send.click(respond, [box, chat, session], outputs).then(lambda s: s, session, session_label)
        box.submit(respond, [box, chat, session], outputs).then(lambda s: s, session, session_label)
        new.click(start, None, [session, chat, checklist, state_json, turn_json, session_label, status])
        resume_btn.click(resume, resume_id, [session, chat, checklist, state_json, turn_json, session_label])
        today_btn.click(set_today, today_box, status)
        demo.load(start, None, [session, chat, checklist, state_json, turn_json, session_label, status])
    return demo


def launch_kwargs() -> dict[str, Any]:
    return {"theme": gr.themes.Soft(primary_hue="teal"), "css": CSS}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="ClaimCheck web UI")
    p.add_argument("--backend", choices=["rules", "hf", "openai_compat"])
    p.add_argument("--today", help="treat this date (YYYY-MM-DD) as today")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    args = p.parse_args(argv)
    settings = Settings.from_env()
    if args.backend:
        settings = replace(settings, backend=args.backend)
    if args.today:
        settings = replace(settings, today_override=date.fromisoformat(args.today))
    configure_logging(settings.log_level)
    demo = build_ui(ConversationManager.from_settings(settings))
    demo.launch(server_port=args.port, share=args.share, **launch_kwargs())


if __name__ == "__main__":
    main()
