# Contribution matrix

Group 23 · AIMLCZG521 Assignment 1 (Phase I). Each member owns one module end to end: its code,
its unit tests, its evaluation and its segment of the video. The same table goes into the report,
with links to each member's commits and their video timestamps.

| Member (name, registration no., GitHub) | Module | Code and data owned | Tests owned | Evaluation owned | Video segment (~3.5 min) | Share |
|---|---|---|---|---|---|---|
| Angatha Ram Kisan R, 2025AA05033 ([@2025aa05033](https://github.com/2025aa05033)) | 1 · Language understanding | `src/claimcheck/nlu/` (prompt, backends, parser, normalise, schema) | `tests/unit/test_rules_nlu.py`, `test_llm_nlu.py`, `test_normalise.py`, `tests/integration/` | NLU: `eval/nlu/` (dev and held-out sets, 3 backends) | NLU evaluation across backends; fallback on broken JSON (N4) | 25% |
| Shashti Kamalesh N M, 2025AA05035 ([@2025aa05035](https://github.com/2025aa05035)) | 2 · Conversation state and flow | `src/claimcheck/dialogue/` (state, tracker, orchestrator, responses, manager) | `tests/unit/test_tracker.py`, `test_orchestrator.py`, `test_conversations.py` | dialogue behaviour in the scenario replays (S2 corrections, S5 confirmation) | UC2 live: accident → theft with the state panel changing | 25% |
| Rajalakshmi S, 2025AA05262 ([@2025aa05262-png](https://github.com/2025aa05262-png)) | 3 · Insurance knowledge: rules and retrieval | `src/claimcheck/domain/`, `data/` (rules, policies, hospitals, policy wording) | `tests/unit/test_rules_engine.py`, `test_checklist.py`, `test_policy_service.py`, `test_retriever.py`, `test_data_integrity.py` | Retrieval: `eval/retrieval/` (BM25 vs embeddings vs hybrid) | UC3 refusal quoting MOT-2.1; UC4 "why passport?"; retrieval results | 25% |
| Manikantan Duraisamy, 2025AB05210 ([@Manikantan84](https://github.com/Manikantan84)) | 4 · Interfaces, observability and end-to-end evaluation | `src/claimcheck/{interface,storage,observability}/`, `scenarios.py`, `metrics.py`, `scripts/`, `notebooks/`, CI | `tests/test_scenarios.py`, `tests/scenarios/`, `tests/negative/`, `test_interfaces.py`, `test_storage_and_tracing.py`, `test_metrics.py` | End to end: `eval/e2e/`, `eval/report.py` | App start-up, resume after restart, traces; end-to-end results | 25% |

Shared: design document, `README.md`, `docs/architecture.md`, report sections (problem, use cases,
architecture, conclusions). AI assistance (Anthropic Claude via Claude Code) is disclosed in the
README and the report.
