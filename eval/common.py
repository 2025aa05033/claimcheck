"""Helpers shared by the three evaluation harnesses: environment capture and result files.

Every result file records what the brief asks for: model ids, numeric precision, library
versions and hardware, so each number in the report can be traced to the run that produced it.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import platform
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "eval" / "results"


def version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def environment(nlu=None, retriever=None) -> dict[str, Any]:
    env: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "packages": {
            p: version(p)
            for p in (
                "claimcheck",
                "torch",
                "transformers",
                "sentence-transformers",
                "rank-bm25",
                "rapidfuzz",
                "dateparser",
                "pydantic",
            )
        },  # fmt: skip
        "gpu": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
    except ImportError:
        pass
    if nlu is not None:
        backend = nlu.backend
        env["nlu"] = {
            "backend": nlu.backend_name,
            "model": getattr(backend, "model", None),
            "revision": getattr(backend, "revision", None),
            "device": getattr(backend, "device", None),
            "dtype": getattr(backend, "dtype", None),
            "decoding": "greedy" if backend is not None else None,
            "max_new_tokens": getattr(backend, "max_new_tokens", None),
            "timeout_s": nlu.timeout_s,
            "short_answer_fast_path": nlu.short_answer_fast_path,
            "startup_error": nlu.startup_error,
        }
    if retriever is not None:
        env["retriever"] = {
            "mode": retriever.mode,
            "embedding_model": getattr(retriever.embedder, "model_name", None),
            "degraded": retriever.degraded,
        }
    return env


def spread(values: list[float]) -> dict[str, float | None]:
    """Mean and standard deviation across repeated runs."""
    if not values:
        return {"mean": None, "std": None}
    return {"mean": statistics.fmean(values), "std": statistics.pstdev(values) if len(values) > 1 else 0.0}


def save(name: str, payload: dict[str, Any]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return path
