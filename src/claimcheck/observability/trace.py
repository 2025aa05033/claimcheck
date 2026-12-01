"""Per-turn tracing and logging.

Every turn produces one flat trace record. Attribute names follow the OpenTelemetry GenAI
semantic conventions (gen_ai.*) where one exists, and use a claimcheck.* prefix otherwise, as
Session 3 recommends, without pulling in the full OpenTelemetry SDK. Records go to the SQLite
traces table (via the session store) and to an append-only JSONL file, which the end-to-end
evaluation and the report read.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("claimcheck.trace")


def configure_logging(level: str = "INFO") -> None:
    """One-line log format for the CLI, API and notebook. Safe to call more than once."""
    root = logging.getLogger()
    if not any(getattr(h, "_claimcheck", False) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        handler._claimcheck = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level)
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "sentence_transformers", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_turn_trace(
    *,
    session_id: str,
    turn: int,
    nlu: Any,
    actions: list[str],
    step: str,
    claim_type: str | None,
    checklist_ready: bool,
    timings_ms: dict[str, float],
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The trace record for one turn (`nlu` is an NLUResult)."""
    record = {
        "trace_id": uuid.uuid4().hex,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "session_id": session_id,
        "turn": turn,
        # OpenTelemetry GenAI attributes
        "gen_ai.operation.name": "chat" if nlu.model else "rules",
        "gen_ai.system": nlu.backend,
        "gen_ai.request.model": nlu.model,
        "gen_ai.usage.input_tokens": nlu.tokens_in,
        "gen_ai.usage.output_tokens": nlu.tokens_out,
        # NLU outcome
        "claimcheck.nlu.intent": nlu.intent.value,
        "claimcheck.nlu.confidence": nlu.confidence,
        "claimcheck.nlu.slots": sorted(nlu.slots),
        "claimcheck.nlu.attempts": nlu.attempts,
        "claimcheck.nlu.json_valid_first_try": nlu.json_valid_first_try,
        "claimcheck.nlu.fallback_used": nlu.fallback_used,
        "claimcheck.nlu.error": nlu.error,
        "claimcheck.nlu.warnings": nlu.warnings,
        # Dialogue outcome
        "claimcheck.action": "+".join(actions),
        "claimcheck.step": step,
        "claimcheck.claim_type": claim_type,
        "claimcheck.checklist_ready": checklist_ready,
        # Timings
        "claimcheck.latency.nlu_ms": timings_ms.get("nlu", 0.0),
        "claimcheck.latency.decide_ms": timings_ms.get("decide", 0.0),
        "claimcheck.latency.store_ms": timings_ms.get("store", 0.0),
        "claimcheck.turn_latency_ms": timings_ms.get("total", 0.0),
    }
    if settings:
        record.update({f"claimcheck.config.{k}": v for k, v in settings.items()})
    return record


class JsonlTracer:
    """Appends trace records to a JSONL file and writes a one-line summary to the log."""

    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, trace: dict[str, Any]) -> None:
        log.info(
            "session=%s turn=%s backend=%s intent=%s action=%s step=%s latency=%.0fms%s",
            trace["session_id"],
            trace["turn"],
            trace["gen_ai.system"],
            trace["claimcheck.nlu.intent"],
            trace["claimcheck.action"],
            trace["claimcheck.step"],
            trace["claimcheck.turn_latency_ms"],
            " FALLBACK" if trace["claimcheck.nlu.fallback_used"] else "",
        )
        if self.path:
            line = json.dumps(trace, ensure_ascii=False)
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
