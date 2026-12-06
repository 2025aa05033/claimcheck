"""Terminal chat. Run:  python -m claimcheck.cli   (or the `claimcheck` command)

    claimcheck                          new conversation (backend from .env; rules by default)
    claimcheck --backend hf             use Qwen on the GPU
    claimcheck --session s-1a2b3c4d     resume a saved conversation
    claimcheck --today 2026-12-06       freeze "today" (reproducible demos)
    claimcheck --say "..." --say "..."  scripted, non-interactive run

Inside the chat:  /state  /checklist  /export md|json  /new  /help  /quit
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import date

from claimcheck.config import Settings
from claimcheck.dialogue.manager import ConversationManager
from claimcheck.dialogue.responses import GREETING
from claimcheck.domain import checklist as cl
from claimcheck.observability.trace import configure_logging

HELP = """Commands:
  /state            show the task state (slots, step, policy)
  /checklist        show the checklist with what is still missing
  /export md|json   print the checklist as Markdown or JSON
  /new              start a new conversation
  /quit             leave (the conversation is saved; resume with --session)"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="claimcheck", description="ClaimCheck terminal chat")
    p.add_argument(
        "--backend", choices=["rules", "hf", "openai_compat"], help="NLU backend (default: from .env)"
    )
    p.add_argument(
        "--retriever", choices=["hybrid", "bm25", "embedding"], help="retrieval mode (default: from .env)"
    )
    p.add_argument("--session", help="resume this session id")
    p.add_argument("--today", help="treat this date (YYYY-MM-DD) as today")
    p.add_argument("--say", action="append", default=[], help="send this message (repeatable); no prompt")
    p.add_argument("--debug", action="store_true", help="show intent, slots and action after each reply")
    p.add_argument("--quiet-logs", action="store_true", help="only show warnings in the log")
    return p.parse_args(argv)


def build_manager(args: argparse.Namespace) -> ConversationManager:
    settings = Settings.from_env()
    overrides = {}
    if args.backend:
        overrides["backend"] = args.backend
    if args.retriever:
        overrides["retriever_mode"] = args.retriever
    if args.today:
        overrides["today_override"] = date.fromisoformat(args.today)
    settings = replace(settings, **overrides)
    configure_logging("WARNING" if args.quiet_logs or not args.debug else settings.log_level)
    return ConversationManager.from_settings(settings)


def show_reply(reply, debug: bool) -> None:
    print(f"\nClaimCheck: {reply.text}\n")
    if debug:
        n = reply.nlu
        print(
            f"  [intent={n['intent']} slots={n['slots']} docs={n['documents_provided']} "
            f"action={reply.action} step={reply.step} backend={n['backend']}"
            f"{' FALLBACK' if n['fallback_used'] else ''} {reply.latency_ms:.0f} ms]\n"
        )


def command(manager: ConversationManager, session_id: str, line: str) -> str | None:
    """Handle a /command. Returns a new session id for /new, 'quit' to stop, else None."""
    cmd, *rest = line.split()
    state = manager.get_state(session_id)
    if cmd in ("/quit", "/exit"):
        return "quit"
    if cmd == "/help":
        print(HELP)
    elif cmd == "/new":
        new_id = manager.new_session()
        print(f"\nStarted a new conversation ({new_id}).\nClaimCheck: {GREETING}\n")
        return new_id
    elif cmd == "/state":
        print(json.dumps(state.model_dump(mode="json", exclude={"history", "previous_checklist"}), indent=1))
    elif cmd in ("/checklist", "/export"):
        if state.checklist is None:
            print("No checklist yet.")
        elif cmd == "/export" and rest and rest[0] == "json":
            print(cl.export(state.checklist, "json"))
        else:
            print(cl.export(state.checklist, "markdown"))
    else:
        print(f"Unknown command {cmd}. Type /help.")
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manager = build_manager(args)
    if args.session:
        if manager.get_state(args.session) is None:
            print(f"No saved conversation {args.session}.", file=sys.stderr)
            return 1
        session_id = args.session
        print(f"Resuming {session_id}.")
    else:
        session_id = manager.new_session()
    backend = manager.nlu.backend_name + (" (degraded: LLM unavailable)" if manager.nlu.degraded else "")
    print(f"ClaimCheck · session {session_id} · NLU backend: {backend}")

    if args.say:
        for text in args.say:
            print(f"You: {text}")
            show_reply(manager.handle(session_id, text), args.debug)
        return 0

    if not args.session:
        print(f"\nClaimCheck: {GREETING}\n(Type /help for commands.)\n")
    while True:
        try:
            line = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            result = command(manager, session_id, line)
            if result == "quit":
                break
            if result:
                session_id = result
            continue
        show_reply(manager.handle(session_id, line), args.debug)
    print(f"Saved. Resume with: claimcheck --session {session_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
