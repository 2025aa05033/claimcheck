# ClaimCheck

A conversational assistant that tells an insurance customer whether their claim is eligible and
builds the exact document checklist for it, with deadlines and the policy clause behind every
item. BITS AIMLCZG521 Conversational AI · Assignment 1 (Phase I) · Group 23.

The user describes what happened in their own words ("my car was stolen from the parking lot last
night, MOT-2026-0311"). ClaimCheck finds the policy, works out the claim type, asks only for what
is still missing, checks cover and dates against the rules, and then tracks the documents the user
already has until nothing required is missing. It handles corrections ("actually it wasn't an
accident, it was stolen"), quotes the policy wording when asked "why do they need my passport?",
and falls back to a rules-only parser if the language model times out or returns broken JSON.

> All policies, people, hospitals and rules are **synthetic**. Group 23 Assurance is fictional and
> nothing here is real insurance advice.

## Results

Held-out test sets, written after all tuning and scored once. Qwen2.5-3B-Instruct in bfloat16 on
an NVIDIA RTX PRO 4500 (BITS Prayogshala), greedy decoding, three runs each. Full tables, dev-set
before/after numbers and charts: [`eval/results/README.md`](eval/results/README.md).

| # | Objective | Target | Measured | Met |
|---|---|---|---|---|
| O1 | Checklists are correct (S1-S5 exact set) | 5 / 5 | 5 / 5 | yes |
| O2 | Intent accuracy · slot F1 (Qwen-3B, held-out) | ≥ 90% · ≥ 0.85 | 100.0% · 0.854 | yes |
| O3 | Valid JSON first try / after 1 retry | ≥ 95% / ≥ 99% | 100.0% / 100.0% | yes |
| O4 | Bot turns until the checklist (median) | ≤ 4 | 2 | yes |
| O5 | Per-turn latency P50 / P95 (GPU, end to end) | ≤ 2.5 s / ≤ 5 s | 1.50 s / 2.07 s | yes |
| O6 | Negative tests pass; fallback on LLM failure | 4 / 4 | 6 / 6 cases (N1-N4) | yes |
| O7 | Retrieval recall@3 (hybrid, line filter) | ≥ 0.90 | 1.000 | yes |
| O8 | End-to-end task success (held-out) | ≥ 90% | 90.0% | yes |

What the comparisons show:

- **NLU.** Qwen2.5-3B on the GPU beats the rules-only parser on intent accuracy (1.000 vs 0.906)
  and slot F1 (0.854 vs 0.787) at 1.07 s per call (P50). Qwen2.5-0.5B on a CPU could not answer
  inside the 8 s budget on any of the 32 utterances, so every call fell back to the rules parser
  and its scores equal the rules-only row: on CPU, the small model is not usable at this budget.
- **Retrieval.** Hybrid retrieval (BM25 + embeddings, reciprocal rank fusion) finds the right
  clause in the top 3 for all 26 questions (recall@3 1.000), against 0.808 for BM25 alone and
  0.962 for embeddings alone.
- **End to end.** All 8 scripted conversations pass on both backends. On the 12 held-out variants
  Qwen completes 10 (83%) and the rules backend 6 (50%), which is where the language model earns
  its place. The two Qwen misses are listed in the results report (a reversed correction after
  the checklist, and documents reported across two turns).
- **Scenario replays.** The five use cases and the negative tests (S1-S5, N1-N4: 14 conversations,
  169 checks) pass on both backends: [`docs/test_evidence_hf.md`](docs/test_evidence_hf.md),
  [`docs/test_evidence_rules.md`](docs/test_evidence_rules.md), transcripts in
  [`docs/transcripts/`](docs/transcripts/).

## Quick start (no GPU needed)

Python 3.10 or later. The default backend is the rules-only parser, so this runs on any laptop.

```bash
git clone https://github.com/2025aa05033/claimcheck.git
cd claimcheck
pip install -r requirements.txt
pip install -e .
pytest                                  # unit tests, use-case replays, negative tests
python -m claimcheck.cli --today 2026-12-06 --debug
```

Then type, for example: `My father is getting knee surgery at Sunrise Multispeciality next week.
Policy HLT-2026-0042.` and answer `14th December.` The use cases are written for 6 Dec 2026, so
`--today` keeps their relative dates ("yesterday", "next week") reproducible.

To use the language model, install the ML extras (`pip install -r requirements-ml.txt`) and set
`CLAIMCHECK_BACKEND=hf` (Qwen in-process, needs a GPU) or `openai_compat` (any OpenAI-compatible
endpoint, for example Ollama on a laptop). Every setting is listed in [`.env.example`](.env.example).

## Ways to run it

| Interface | Command | Notes |
|---|---|---|
| CLI | `python -m claimcheck.cli [--backend hf] [--today YYYY-MM-DD] [--debug]` | `--session <id>` resumes a saved conversation; `--say "…"` sends messages without a prompt |
| Web UI | `python -m claimcheck.interface.ui [--backend hf] [--share]` | Chat on the left; the live checklist, task state and last-turn NLU on the right |
| REST API | `uvicorn claimcheck.interface.api:app` | `POST /sessions`, `POST /sessions/{id}/messages`, `GET /sessions/{id}/checklist`; docs at `/docs` |
| Prayogshala | [`notebooks/prayogshala_demo.ipynb`](notebooks/prayogshala_demo.ipynb) | GPU check, install, tests, use-case replays with Qwen, the three evaluations, chat UI |

Conversations are saved in SQLite (`var/claimcheck.db`) and every turn is traced to
`var/traces.jsonl` (intent, slots, action, latency per stage, fallback, token counts).

## How it works

```
message → NLU (Qwen or rules; JSON validated, guarded, retried once, rules fallback)
        → state tracker (merge slots, corrections, confirmations)
        → orchestrator (next action by priority rules)
        → rules engine + retriever (eligibility, checklist, deadlines, clause quotes)
        → template responses → SQLite session + trace
```

The language model only *understands* the message; every decision (cover, dates, documents,
deadlines) comes from [`data/rules.yaml`](data/rules.yaml) and the policy wording, so the answer
is never invented. Adding a claim type is a data change: the tenth one (travel passport loss) was
added without touching Python. Design detail: [`docs/architecture.md`](docs/architecture.md).

| Folder | What is in it |
|---|---|
| `src/claimcheck/nlu/` | Module 1: prompt, backends (rules, Hugging Face, OpenAI-compatible), parser and guards, value normalisers |
| `src/claimcheck/dialogue/` | Module 2: task state, tracker, orchestrator, responses, conversation manager |
| `src/claimcheck/domain/` | Module 3: policy service, rules engine, checklist, hybrid retriever |
| `src/claimcheck/interface/`, `storage/`, `observability/` | Module 4: CLI, REST API, Gradio UI, SQLite store, tracing |
| `data/` | Synthetic policies, claim rules (10 claim types), hospitals, policy wording (40 clauses) |
| `tests/` | Unit tests, use-case replays (`tests/scenarios/`), negative tests (`tests/negative/`) |
| `eval/` | NLU, retrieval and end-to-end evaluations, results and the report generator |

## Reproducing the evaluations

On a GPU (the notebook runs all of this):

```bash
python eval/nlu/run.py --set test --backend hf --runs 3
python eval/nlu/run.py --set test --backend rules --runs 3
python eval/retrieval/run.py
python eval/e2e/run.py --set test --backend hf --runs 3
python eval/e2e/run.py --set test --backend rules --runs 3
python scripts/run_scenarios.py --backend hf
python eval/report.py                   # rewrites eval/results/README.md and the charts
```

Every result file records the model, revision, precision, library versions and hardware.

How the numbers were measured:

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` (revision `main`) via Hugging Face Transformers, in-process |
| Precision | bfloat16, no quantization |
| Decoding | greedy, at most 256 new tokens, 8 s timeout per call, one retry on invalid JSON |
| Batch size | 1 (one user message per model call, as in a live conversation) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Workloads | NLU: 32 held-out utterances · retrieval: 26 questions over 40 clauses · end to end: 8 scripted conversations + 12 held-out variants |
| Repetitions | 3 runs per configuration (mean and standard deviation reported) |
| Latency | wall-clock time per NLU call, and per conversation turn end to end (NLU + decision + storage) |
| Hardware | NVIDIA RTX PRO 4500 Blackwell (BITS Prayogshala), CUDA 12.8, Python 3.12.3, torch 2.8.0 |

## Team

| Member | Registration no. | GitHub | Module |
|---|---|---|---|
| Angatha Ram Kisan R | 2025AA05033 | [@2025aa05033](https://github.com/2025aa05033) | 1 · Language understanding (NLU), repository setup |
| Shashti Kamalesh N M | 2025AA05035 | [@2025aa05035](https://github.com/2025aa05035) | 2 · Conversation state and flow |
| Rajalakshmi S | 2025AA05262 | [@2025aa05262-png](https://github.com/2025aa05262-png) | 3 · Insurance knowledge: rules and retrieval |
| Manikantan Duraisamy | 2025AB05210 | [@Manikantan84](https://github.com/Manikantan84) | 4 · Interfaces, observability and end-to-end evaluation |

Who wrote, tested and evaluated what: [`docs/contribution_matrix.md`](docs/contribution_matrix.md).

## AI assistance

We used Anthropic Claude (through Claude Code) as a coding assistant for parts of the
implementation, tests and documentation. Every change was reviewed, run and tested by the team
member who owns that module, and all design decisions and evaluation results are our own.

## Phase II

Phase II extends this same repository. The Phase I submission is the tag `assignment-1`.

## References

- Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115, 2024. Model card:
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
- N. Reimers and I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*.
  EMNLP 2019. Model card: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- S. Robertson and H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond*.
  Foundations and Trends in Information Retrieval, 2009. Implementation: `rank-bm25`.
- G. V. Cormack, C. L. A. Clarke and S. Büttcher. *Reciprocal Rank Fusion outperforms Condorcet and
  individual Rank Learning Methods*. SIGIR 2009.
- T. Wolf et al. *Transformers: State-of-the-Art Natural Language Processing*. EMNLP 2020 (System
  Demonstrations).
- Gradio (web UI), FastAPI (REST API), Pydantic (schemas and validation), RapidFuzz (fuzzy
  matching), dateparser (dates); per-turn traces follow the OpenTelemetry GenAI semantic
  conventions.

## Links

- Repository: https://github.com/2025aa05033/claimcheck (tag `assignment-1`)
- Prayogshala notebook: [`notebooks/prayogshala_demo.ipynb`](notebooks/prayogshala_demo.ipynb)
- Results report: [`eval/results/README.md`](eval/results/README.md)
- Architecture: [`docs/architecture.md`](docs/architecture.md)
