"""Replay every scenario and write the report evidence.

    python scripts/run_scenarios.py                    # rules backend
    python scripts/run_scenarios.py --backend hf       # Qwen on the GPU (Prayogshala)

Writes:
    docs/test_evidence_<backend>.md     expected vs actual for every check, pass/fail per scenario
    docs/transcripts/<backend>/<id>.md  one transcript per scenario (the report's use-case transcripts)
Exit code 1 if any scenario fails.
"""

from __future__ import annotations

import argparse
import platform
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from claimcheck import __version__  # noqa: E402
from claimcheck.config import Settings  # noqa: E402
from claimcheck.dialogue.services import Domain  # noqa: E402
from claimcheck.nlu.parser import build_nlu  # noqa: E402
from claimcheck.scenarios import ScenarioResult, load_scenarios, run_scenario  # noqa: E402


def cell(value) -> str:
    text = str(value).replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= 90 else text[:87] + "…"


def evidence(results: list[ScenarioResult], scenarios: list[dict], meta: dict) -> str:
    passed = sum(r.passed for r in results)
    checks = sum(len(r.checks) for r in results)
    ok_checks = sum(c.passed for r in results for c in r.checks)
    lines = [
        f"# Test evidence: scenario replays ({meta['backend']})",
        "",
        f"Generated {meta['when']} · ClaimCheck {__version__} · NLU backend `{meta['backend']}`"
        + (f" (`{meta['model']}`)" if meta["model"] else "")
        + f" · retrieval `{meta['retriever']}` · Python {platform.python_version()}",
        "",
        f"**{passed} / {len(results)} scenarios passed · {ok_checks} / {checks} checks passed.**",
        "",
        "| ID | Scenario | Type | Turns | Checks | Result |",
        "|---|---|---|---|---|---|",
    ]
    for sc, r in zip(scenarios, results, strict=True):
        kind = "negative" if sc.get("negative") else sc.get("use_case", "")
        result = "PASS" if r.passed else ("ERROR" if r.error else "FAIL")
        lines.append(
            f"| {r.id} | {cell(r.name)} | {kind} | {len(sc['turns'])} | "
            f"{sum(c.passed for c in r.checks)}/{len(r.checks)} | **{result}** |"
        )
    for sc, r in zip(scenarios, results, strict=True):
        lines += ["", f"## {r.id}: {r.name}", ""]
        if sc.get("today"):
            lines.append(f"Today is fixed at {sc['today']}. Backend: `{r.backend}`. Took {r.seconds:.2f} s.")
            lines.append("")
        if r.error:
            lines += [f"**Error:** `{r.error}`", ""]
        lines += ["| Where | Check | Expected | Actual | Result |", "|---|---|---|---|---|"]
        for c in r.checks:
            lines.append(
                f"| {c.where} | {cell(c.name)} | {cell(c.expected)} | {cell(c.actual)} "
                f"| {'✅' if c.passed else '❌'} |"
            )
    return "\n".join(lines) + "\n"


def transcript(r: ScenarioResult, sc: dict) -> str:
    lines = [f"# {r.id}: {r.name}", "", f"Backend `{r.backend}` · today {sc.get('today')} · "
             f"{'passed' if r.passed else 'FAILED'}", ""]  # fmt: skip
    for (role, text), reply in zip(r.transcript, [x for x in r.replies for _ in (0, 1)], strict=True):
        if role == "user":
            lines += [f"**User:** {text}", ""]
        else:
            lines += [
                f"**ClaimCheck** _(intent `{reply.intent}` → `{reply.action}`, step `{reply.step}`)_:",
                "",
            ]
            lines += [text, ""]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="rules", choices=["rules", "hf", "openai_compat"])
    p.add_argument("--retriever", default="hybrid", choices=["hybrid", "bm25", "embedding"])
    p.add_argument("--out", default=str(ROOT / "docs"))
    args = p.parse_args()

    settings = replace(Settings.from_env(), backend=args.backend, retriever_mode=args.retriever)
    domain = Domain.from_dir(settings.data_dir, settings.retriever_mode, settings.embedding_model)
    nlu = build_nlu(settings, domain.engine)
    if args.backend != "rules" and nlu.backend is None:
        print(f"Backend {args.backend} unavailable: {nlu.startup_error}", file=sys.stderr)
        return 2

    scenarios = load_scenarios(ROOT / "tests" / "scenarios", ROOT / "tests" / "negative")
    results = []
    for sc in scenarios:
        r = run_scenario(sc, domain, nlu)
        results.append(r)
        print(
            f"{r.id:5} {'PASS' if r.passed else 'FAIL'}  {len(r.checks):3} checks  "
            f"{r.seconds:6.2f}s  {r.name}"
        )
        for c in r.failures:
            print(f"        {c.where}: {c.name}: expected {c.expected!r}, got {c.actual!r}")
        if r.error:
            print(f"        ERROR {r.error}")

    out = Path(args.out)
    (out / "transcripts" / args.backend).mkdir(parents=True, exist_ok=True)
    meta = {
        "backend": args.backend,
        "model": getattr(nlu.backend, "model", None),
        "retriever": domain.retriever.mode,
        "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    (out / f"test_evidence_{args.backend}.md").write_text(
        evidence(results, scenarios, meta), encoding="utf-8"
    )
    for sc, r in zip(scenarios, results, strict=True):
        (out / "transcripts" / args.backend / f"{r.id}.md").write_text(transcript(r, sc), encoding="utf-8")
    passed = sum(r.passed for r in results)
    print(f"\n{passed}/{len(results)} scenarios passed. Wrote {out / f'test_evidence_{args.backend}.md'}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
