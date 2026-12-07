"""End-to-end evaluation (Module 4): task success, turns to checklist and turn latency over the
use-case scenarios (tests/scenarios) and variants (eval/e2e/variants_test.yaml, held out; or
variants_dev.yaml, used for error analysis), replayed
through the full system: NLU, tracker, orchestrator, rules, retrieval and responses.

    python eval/e2e/run.py --backend rules
    python eval/e2e/run.py --backend hf            # Qwen2.5-3B on the GPU

Task success = every final-state check of the conversation passes (right claim type,
checklist, deadlines, outcome). Results: eval/results/e2e_<set>_<backend>.json
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import ROOT, environment, save, spread  # noqa: E402

from claimcheck.config import Settings  # noqa: E402
from claimcheck.dialogue.services import Domain  # noqa: E402
from claimcheck.metrics import mean, percentile, rate  # noqa: E402
from claimcheck.nlu.parser import build_nlu  # noqa: E402
from claimcheck.scenarios import load_scenarios, run_scenario  # noqa: E402


def task_success(result) -> bool:
    """The outcome is right: no crash and every final check passes (per-turn wording may vary)."""
    return result.error is None and all(c.passed for c in result.checks if c.where == "final")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="rules", choices=["rules", "hf", "openai_compat"])
    p.add_argument("--retriever", default="hybrid", choices=["hybrid", "bm25", "embedding"])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument(
        "--set", default="test", choices=["dev", "test"], help="dev variants or held-out test variants"
    )
    args = p.parse_args()

    settings = replace(Settings.from_env(), backend=args.backend, retriever_mode=args.retriever)
    domain = Domain.from_dir(settings.data_dir, settings.retriever_mode, settings.embedding_model)
    nlu = build_nlu(settings, domain.engine)
    if args.backend != "rules" and nlu.backend is None:
        sys.exit(f"backend unavailable: {nlu.startup_error}")
    scenarios = load_scenarios(
        ROOT / "tests" / "scenarios", ROOT / "eval" / "e2e" / f"variants_{args.set}.yaml"
    )

    runs = []
    for i in range(args.runs):
        rows, latencies, fallbacks = [], [], []
        for sc in scenarios:
            r = run_scenario(sc, domain, nlu)
            latencies += [x.latency_ms for x in r.replies]
            fallbacks += [bool(x.nlu.get("fallback_used")) for x in r.replies]
            rows.append({
                "id": r.id, "name": r.name, "use_case": sc.get("use_case"),
                "variant": sc["id"].startswith("V"),
                "turns": len(sc["turns"]), "task_success": task_success(r), "all_checks_passed": r.passed,
                "turns_to_checklist": r.turns_to_checklist, "error": r.error,
                "failed_final_checks": [f"{c.name}: expected {c.expected!r}, got {c.actual!r}"
                                        for c in r.failures if c.where == "final"],
            })  # fmt: skip
        to_checklist = [x["turns_to_checklist"] for x in rows if x["turns_to_checklist"]]
        metrics = {
            "n": len(rows),
            "task_success": rate(x["task_success"] for x in rows),
            "task_success_scenarios": rate(x["task_success"] for x in rows if not x["variant"]),
            "task_success_variants": rate(x["task_success"] for x in rows if x["variant"]),
            "turns_to_checklist_median": percentile(to_checklist, 50),
            "turns_to_checklist_mean": mean(to_checklist),
            "turn_latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95),
                                "mean": mean(latencies), "turns": len(latencies)},
            "fallback_rate": rate(fallbacks),
        }  # fmt: skip
        runs.append({"metrics": metrics, "rows": rows})
        m = metrics
        print(
            f"run {i + 1}/{args.runs}: task success {m['task_success']:.3f} "
            f"(scenarios {m['task_success_scenarios']:.3f}, variants {m['task_success_variants']:.3f}) · "
            f"median turns to checklist {m['turns_to_checklist_median']} · "
            f"latency p50 {m['turn_latency_ms']['p50']:.0f} ms p95 {m['turn_latency_ms']['p95']:.0f} ms · "
            f"fallback {m['fallback_rate']:.3f}"
        )
        for row in rows:
            if not row["task_success"]:
                print(f"    FAILED {row['id']} {row['name']}: {row['error'] or row['failed_final_checks']}")

    def across(fn):
        return spread([fn(r["metrics"]) for r in runs])

    summary = {
        "task_success": across(lambda m: m["task_success"]),
        "task_success_scenarios": across(lambda m: m["task_success_scenarios"]),
        "task_success_variants": across(lambda m: m["task_success_variants"]),
        "turns_to_checklist_median": across(lambda m: m["turns_to_checklist_median"]),
        "latency_p50_ms": across(lambda m: m["turn_latency_ms"]["p50"]),
        "latency_p95_ms": across(lambda m: m["turn_latency_ms"]["p95"]),
        "fallback_rate": across(lambda m: m["fallback_rate"]),
    }
    payload = {
        "evaluation": "e2e", "set": args.set, "backend": args.backend, "runs": args.runs,
        "environment": environment(nlu=nlu, retriever=domain.retriever), "summary": summary, "per_run": runs,
    }  # fmt: skip
    path = save(f"e2e_{args.set}_{args.backend}", payload)
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
