"""NLU evaluation (Module 1): intent accuracy, slot P/R/F1, document F1, valid-JSON rate,
fallback rate and latency on a labelled set: eval/nlu/testset.yaml (held out, the
reported numbers) or eval/nlu/devset.yaml (used for error analysis).

    python eval/nlu/run.py --backend rules
    python eval/nlu/run.py --backend hf                                    # Qwen2.5-3B, GPU
    python eval/nlu/run.py --backend hf --device cpu --model Qwen/Qwen2.5-0.5B-Instruct --runs 1
    python eval/nlu/run.py --backend openai_compat                         # Ollama / API

The short-answer fast path is OFF by default here, so the LLM answers every utterance and is
measured on its own (with the NLU module's validation, grounding and fallback around it).
Results: eval/results/nlu_<set>_<tag>.json
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml  # noqa: E402
from common import ROOT, environment, save, spread  # noqa: E402

from claimcheck.config import Settings  # noqa: E402
from claimcheck.domain.rules_engine import RulesEngine  # noqa: E402
from claimcheck.metrics import mean, percentile, rate, set_scores, slot_scores  # noqa: E402
from claimcheck.nlu.parser import NLU, build_nlu  # noqa: E402
from claimcheck.nlu.schema import NLUContext  # noqa: E402

DEFAULT_TODAY = date(2026, 12, 6)


def context(item: dict) -> NLUContext:
    c = item.get("context", {})
    return NLUContext(
        today=c.get("today", DEFAULT_TODAY),
        step="TRACKING_DOCS"
        if c.get("checklist")
        else ("CONFIRMING" if c.get("pending_confirmation") else "COLLECTING"),
        expected_slot=c.get("expected_slot"),
        pending_confirmation=c.get("pending_confirmation", False),
        line=c.get("line"),
        claim_type=c.get("claim_type"),
        known_slots={k: str(v) if isinstance(v, date) else v for k, v in c.get("known_slots", {}).items()},
        checklist_doc_ids=c.get("checklist", []),
    )


def canonical(slots: dict, engine: RulesEngine) -> dict:
    """Compare like with like: ISO strings for dates, official hospital names."""
    out = {}
    for k, v in slots.items():
        if isinstance(v, date):
            v = v.isoformat()
        if k == "hospital_name":
            h = engine.hospitals.find(str(v))
            v = h.name if h else str(v)
        out[k] = v
    return out


def build(args) -> NLU:
    settings = replace(Settings.from_env(), backend=args.backend)
    if args.model:
        settings = (
            replace(settings, hf_model_id=args.model)
            if args.backend == "hf"
            else replace(settings, openai_model=args.model)
        )
    if args.timeout:
        settings = replace(settings, llm_timeout_s=args.timeout)
    engine = RulesEngine.from_dir(settings.data_dir)
    if args.backend == "hf" and args.device:
        from claimcheck.nlu.backends.hf import HFBackend

        backend = HFBackend(settings.hf_model_id, settings.hf_model_revision, settings.hf_dtype,
                            settings.llm_max_new_tokens, device=args.device)  # fmt: skip
        nlu = NLU(engine, backend=backend, timeout_s=settings.llm_timeout_s)
    else:
        nlu = build_nlu(settings, engine)
    nlu.short_answer_fast_path = args.fast_path
    if args.backend != "rules" and nlu.backend is None:
        sys.exit(f"backend unavailable: {nlu.startup_error}")
    return nlu


def evaluate(nlu: NLU, items: list[dict]) -> tuple[dict, list[dict]]:
    engine = nlu.engine
    rows = []
    for item in items:
        r = nlu.parse(item["text"], context(item))
        gold = item["gold"]
        pred_slots = canonical(r.slots, engine)
        gold_slots = canonical(gold.get("slots", {}), engine)
        rows.append({
            "id": item["id"], "text": item["text"],
            "gold_intent": gold["intent"], "pred_intent": r.intent.value,
            "gold_slots": gold_slots, "pred_slots": pred_slots,
            "gold_docs": gold.get("documents", []), "pred_docs": r.documents_provided,
            "gold_about": gold.get("about"), "pred_about": r.about,
            "latency_ms": r.latency_ms, "attempts": r.attempts,
            "json_valid_first_try": r.json_valid_first_try, "fallback_used": r.fallback_used,
            "error": r.error, "warnings": r.warnings, "tokens_in": r.tokens_in, "tokens_out": r.tokens_out,
        })  # fmt: skip
    llm_rows = [x for x in rows if x["attempts"]]
    about_rows = [x for x in rows if x["gold_about"]]
    metrics = {
        "n": len(rows),
        "intent_accuracy": rate(x["gold_intent"] == x["pred_intent"] for x in rows),
        "slots": slot_scores([x["gold_slots"] for x in rows], [x["pred_slots"] for x in rows]),
        "documents": set_scores([x["gold_docs"] for x in rows], [x["pred_docs"] for x in rows]),
        "about_accuracy": rate(x["gold_about"] == x["pred_about"] for x in about_rows),
        "exact_match": rate(
            x["gold_intent"] == x["pred_intent"]
            and x["gold_slots"] == x["pred_slots"]
            and sorted(x["gold_docs"]) == sorted(x["pred_docs"])
            for x in rows
        ),  # fmt: skip
        "llm_calls": len(llm_rows),
        "json_valid_first_try": rate(x["json_valid_first_try"] for x in llm_rows),
        "json_valid_after_retry": rate(not x["fallback_used"] for x in llm_rows),
        "fallback_rate": rate(x["fallback_used"] for x in llm_rows),
        "latency_ms": {
            "mean": mean(x["latency_ms"] for x in rows),
            "p50": percentile([x["latency_ms"] for x in rows], 50),
            "p95": percentile([x["latency_ms"] for x in rows], 95),
        },
        "tokens_in_mean": mean(x["tokens_in"] for x in llm_rows if x["tokens_in"]),
        "tokens_out_mean": mean(x["tokens_out"] for x in llm_rows if x["tokens_out"]),
    }
    return metrics, rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="rules", choices=["rules", "hf", "openai_compat"])
    p.add_argument("--model", help="model id (hf) or model name (openai_compat)")
    p.add_argument("--device", choices=["cuda", "cpu"], help="hf only; default: cuda if available")
    p.add_argument("--timeout", type=float, help="per-call LLM timeout in seconds")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--fast-path", action="store_true", help="enable the short-answer fast path")
    p.add_argument("--set", default="test", choices=["dev", "test"], help="dev set or held-out test set")
    p.add_argument("--tag", help="name of the result file (default: derived from the backend)")
    args = p.parse_args()

    items = yaml.safe_load((ROOT / "eval" / "nlu" / f"{args.set}set.yaml").read_text(encoding="utf-8"))
    nlu = build(args)
    env = environment(nlu=nlu)
    device = env["nlu"]["device"]
    tag = args.tag or (
        args.backend
        if args.backend == "rules"
        else f"{args.backend}_{(env['nlu']['model'] or '').split('/')[-1]}_{device or 'api'}"
    )

    runs = []
    for i in range(args.runs):
        metrics, rows = evaluate(nlu, items)
        runs.append({"metrics": metrics, "rows": rows})
        m = metrics
        print(
            f"run {i + 1}/{args.runs}: intent {m['intent_accuracy']:.3f} · slot F1 {m['slots']['f1']:.3f} · "
            f"docs F1 {m['documents']['f1']:.3f} · exact {m['exact_match']:.3f} · "
            f"JSON first try {m['json_valid_first_try'] if m['json_valid_first_try'] is not None else '-'} · "
            f"fallback {m['fallback_rate'] if m['fallback_rate'] is not None else '-'} · "
            f"p50 {m['latency_ms']['p50']:.0f} ms · p95 {m['latency_ms']['p95']:.0f} ms"
        )

    def across(fn):
        return spread([fn(r["metrics"]) for r in runs if fn(r["metrics"]) is not None])

    summary = {
        "intent_accuracy": across(lambda m: m["intent_accuracy"]),
        "slot_precision": across(lambda m: m["slots"]["precision"]),
        "slot_recall": across(lambda m: m["slots"]["recall"]),
        "slot_f1": across(lambda m: m["slots"]["f1"]),
        "documents_f1": across(lambda m: m["documents"]["f1"]),
        "about_accuracy": across(lambda m: m["about_accuracy"]),
        "exact_match": across(lambda m: m["exact_match"]),
        "json_valid_first_try": across(lambda m: m["json_valid_first_try"]),
        "json_valid_after_retry": across(lambda m: m["json_valid_after_retry"]),
        "fallback_rate": across(lambda m: m["fallback_rate"]),
        "latency_p50_ms": across(lambda m: m["latency_ms"]["p50"]),
        "latency_p95_ms": across(lambda m: m["latency_ms"]["p95"]),
        "tokens_in_mean": across(lambda m: m["tokens_in_mean"]),
    }
    errors = [
        {
            k: r[k]
            for k in (
                "id",
                "text",
                "gold_intent",
                "pred_intent",
                "gold_slots",
                "pred_slots",
                "gold_docs",
                "pred_docs",
                "error",
                "warnings",
            )
        }  # fmt: skip
        for r in runs[0]["rows"]
        if r["gold_intent"] != r["pred_intent"]
        or r["gold_slots"] != r["pred_slots"]
        or sorted(r["gold_docs"]) != sorted(r["pred_docs"])
    ]
    payload = {
        "evaluation": "nlu", "set": args.set, "tag": tag, "runs": args.runs, "environment": env,
        "summary": summary, "errors_run1": errors, "per_run": runs,
    }  # fmt: skip
    path = save(f"nlu_{args.set}_{tag}", payload)
    print(f"{len(errors)} utterances not fully correct in run 1. Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
