"""Retrieval evaluation (Module 3): recall@1, recall@3 and MRR for BM25, embeddings and hybrid
(reciprocal rank fusion), with and without the policy-line filter.

    python eval/retrieval/run.py            # needs requirements-ml.txt for the embedding modes

Retrieval is deterministic, so the three runs differ only in latency.
Results: eval/results/retrieval.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml  # noqa: E402
from common import ROOT, environment, save, spread  # noqa: E402

from claimcheck.config import Settings  # noqa: E402
from claimcheck.domain.retriever import MODES, Retriever  # noqa: E402
from claimcheck.metrics import mean, percentile, recall_at_k, reciprocal_rank  # noqa: E402

RUNS = 3


def score(retriever: Retriever, questions: list[dict], mode: str, use_line: bool) -> dict:
    rows, latencies = [], []
    for item in questions:
        t0 = time.perf_counter()
        hits = retriever.search(item["q"], line=item["line"] if use_line else None, k=10, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked = [h.clause.id for h in hits]
        relevant = set(item["relevant"])
        rows.append({
            "q": item["q"], "relevant": item["relevant"], "top3": ranked[:3],
            "r1": recall_at_k(relevant, ranked, 1), "r3": recall_at_k(relevant, ranked, 3),
            "rr": reciprocal_rank(relevant, ranked),
        })  # fmt: skip
    return {
        "recall@1": mean(r["r1"] for r in rows),
        "recall@3": mean(r["r3"] for r in rows),
        "mrr": mean(r["rr"] for r in rows),
        "latency_ms_p50": percentile(latencies, 50),
        "misses@3": [
            {"q": r["q"], "relevant": r["relevant"], "top3": r["top3"]} for r in rows if not r["r3"]
        ],
    }


def main() -> int:
    questions = yaml.safe_load((ROOT / "eval" / "retrieval" / "questions.yaml").read_text(encoding="utf-8"))
    settings = Settings.from_env()
    retriever = Retriever.from_dir(settings.data_dir, mode="hybrid", embedding_model=settings.embedding_model)
    if retriever.degraded:
        print("sentence-transformers unavailable: only BM25 can be evaluated", file=sys.stderr)
    modes = ["bm25"] if retriever.degraded else list(MODES)

    results = {}
    for use_line in (True, False):
        for mode in modes:
            runs = [score(retriever, questions, mode, use_line) for _ in range(RUNS)]
            key = f"{mode}{'' if use_line else '_all_lines'}"
            first = runs[0]
            results[key] = {
                "mode": mode, "line_filter": use_line,
                "recall@1": first["recall@1"], "recall@3": first["recall@3"], "mrr": first["mrr"],
                "latency_ms_p50": spread([r["latency_ms_p50"] for r in runs]),
                "misses@3": first["misses@3"],
            }  # fmt: skip
            print(
                f"{key:22} R@1 {first['recall@1']:.3f}  R@3 {first['recall@3']:.3f}  MRR {first['mrr']:.3f}  "
                f"p50 {results[key]['latency_ms_p50']['mean']:.1f} ms  misses@3: {len(first['misses@3'])}"
            )
    payload = {
        "evaluation": "retrieval", "n_questions": len(questions), "runs": RUNS,
        "environment": environment(retriever=retriever), "results": results,
    }  # fmt: skip
    path = save("retrieval", payload)
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
