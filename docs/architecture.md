# ClaimCheck architecture

This is the design as built. It follows the approved design document and records where the
implementation added to it (mainly the NLU safety layer, section 4).

## 1. Layers

The layers follow the Session 3 reference architecture: channels → conversation manager →
orchestrator → LLM layer → tools → state stores, with guardrails and observability across them.

```mermaid
flowchart TB
  U(["User"]) --> UI["Gradio UI / CLI"]
  X(["Other apps"]) --> API["FastAPI REST API"]
  UI --> CM
  API --> CM
  subgraph core["claimcheck core"]
    CM["Conversation Manager<br/>per-turn loop"] --> NLU["NLU<br/>LLM → JSON → validate → ground"]
    NLU --> DST["Dialogue State Tracker<br/>merge slots · corrections"]
    DST --> ORC["Workflow Orchestrator<br/>next_action(state)"]
    ORC --> RB["Response Builder<br/>templates"]
  end
  NLU -.-> B1["hf backend<br/>Qwen2.5-3B · transformers"]
  NLU -.-> B2["openai_compat backend<br/>Ollama / hosted API"]
  NLU -.-> B3["rules backend<br/>regex + rapidfuzz"]
  ORC --> PS[("Policy Service<br/>policies.json")]
  ORC --> RE["Rules Engine<br/>rules.yaml"]
  ORC --> DT["Checklist tracker"]
  ORC --> KR["Knowledge Retriever<br/>BM25 + embeddings · RRF"]
  RE --> HN[("network_hospitals.json")]
  KR --> PW[("policy_wording/*.md<br/>40 clauses")]
  CM <--> DB[("SQLite<br/>sessions · messages · traces")]
  CM --> TR[("traces.jsonl")]
  TR -.-> EV["Evaluations<br/>NLU · retrieval · end to end"]
```

## 2. One turn

```mermaid
sequenceDiagram
  actor User
  participant CM as Conversation Manager
  participant S as SQLite
  participant N as NLU
  participant T as State Tracker
  participant O as Orchestrator
  participant D as Domain services
  participant R as Response Builder
  User->>CM: message + session_id
  CM->>S: load task state (incl. last 6 turns)
  CM->>N: text + compact state (NLUContext)
  N-->>CM: NLUResult (intent, slots, documents, provenance)
  CM->>T: apply(state, NLUResult)
  T-->>CM: new state + corrections + invalid slots
  CM->>O: next_action(state)
  O->>D: lookup / check_eligibility / build_checklist / retrieve clauses
  D-->>O: results
  O-->>CM: Action (+ follow-up)
  CM->>R: render(Action, state)
  R-->>CM: reply text
  CM->>S: save state, messages, trace
  CM-->>User: Reply (text, checklist, step, state)
```

## 3. Module interfaces

| Module | Interface | Responsibility |
|---|---|---|
| `dialogue.manager` | `ConversationManager.handle(session_id, text) -> Reply` | single entry point for UI, API, CLI, tests and evaluations; runs the turn loop |
| `nlu.parser` | `NLU.parse(text, NLUContext) -> NLUResult` | input guard, backend call, validation, retry, fallback, grounding, normalisation |
| `nlu.backends.*` | `LLMBackend.complete_json(messages, schema, timeout) -> LLMResponse` | `hf`, `openai_compat`; raise `BackendTimeout` / `BackendError` |
| `dialogue.tracker` | `apply(state, nlu, domain, today) -> TrackerResult` | merge slots, log corrections, validate values, apply confirmations, clear dependent data |
| `dialogue.orchestrator` | `next_action(state, nlu, events, domain, today, text) -> Action` | deterministic priority rules; no side effects |
| `dialogue.responses` | `render(action, state, events, nlu, domain) -> str` | template replies; never invents facts |
| `domain.policy_service` | `validate_format(no)`, `lookup(no) -> Policy`, `HospitalDirectory.find(name)` | mock policy database, fuzzy hospital matching |
| `domain.rules_engine` | `covered_claim_types`, `missing_slots`, `validate_slot`, `check_eligibility`, `build_checklist` | interprets `rules.yaml` |
| `domain.checklist` | `mark_provided`, `missing`, `carry_over`, `export(fmt)` | document tracking, rebuild after corrections, Markdown/JSON export |
| `domain.retriever` | `search(query, line, k, mode) -> list[Hit]`, `get(clause_id)`, `best_sentence(clause, query)` | hybrid BM25 + embedding search with reciprocal rank fusion; BM25-only fallback |
| `storage.sqlite_store` | `load`, `save`, `append_message`, `log_trace`, `messages`, `traces`, `transcript` | persistence |
| `observability.trace` | `build_turn_trace(...)`, `JsonlTracer.record(trace)` | per-turn trace records |

## 4. Language understanding pipeline

The LLM only **understands**; its output passes through layers of deterministic checks before it
can change the state. Most of these layers were added because the evaluations showed a concrete
failure (noted in brackets).

1. **Input guard.** Empty messages and prompt-injection attempts never reach the LLM (N1, N2).
2. **Short-answer fast path.** When the bot just asked one question and the reply is up to four
   words that the rules read as exactly that answer ("not yet", "14th December"), or a clear yes/no
   to a pending proposal, the LLM is skipped. [Qwen read "not yet" as a request for a human.]
3. **LLM call.** Prompt = system rules + 5 worked examples + compact state + last 6 turns + the
   message; enums for claim types and document ids come from `rules.yaml` (~1.9k tokens).
4. **Validation and one retry.** Pydantic schema; on invalid JSON the model is told what was
   wrong and asked once more; a timeout, backend error or second failure falls back to the
   rules backend and the reply says "reduced mode" (N4).
5. **Sanitising.** Unknown slots, documents and claim types are dropped; near-miss names
   (`motor.thief`, `third_party_injured`) are mapped when clearly closest to one valid id.
6. **Grounding.** Values must come from the user's words: the typed policy number (never a
   "fixed" one, UC3); dates only if the message has a date (re-read from the user's words, so our
   code does the date maths); amounts compared by value; hospital names by word; documents only
   for statements that name them. A very short reply only answers the question asked.
7. **Consistency with the policy.** A claim type or detail from another insurance line than the
   policy's is dropped. [Qwen chose a health claim for a travel policy.]
8. **Rules cross-check (fill gaps, never override).** If the LLM leaves out the claim type, policy
   number, a date, an amount or a hospital that the rules read with a clear pattern, the rules value
   is used. [Qwen labelled UC2's "it was stolen" as a correction but gave no claim type.]
9. **Explicit consent.** While a change is pending, a clear leading yes or no decides, whatever the
   LLM says. [Qwen read "no, don't switch" as a yes.]
10. **Intent follows the state.** "Correction" needs a known value to change; confirm/deny need a
    pending proposal.
11. **Normalisation.** Dates (day-first, relative, year-aware), amounts (₹, lakh, crore, k),
    yes/no and enums become canonical values; unparseable values are reported, not guessed.

Every step that changes the LLM's output adds a warning to the result, so the traces show how often
each guard fires.

## 5. Dialogue state

| Layer | Contents | Stored in | Used for |
|---|---|---|---|
| Dialogue history | user and bot messages | SQLite `messages`; last 6 turns in the state | transcripts; LLM context |
| Task state | intent, slots (value, status, turn), step, expected slot, policy, eligibility, checklist, pending confirmation, corrections, flags | SQLite `sessions` (JSON) | every decision |
| Trace log | trace id, backend, model, tokens, attempts, JSON valid, fallback, intent, action, step, latencies | SQLite `traces` + `traces.jsonl` | evaluation, debugging, report |

Correction policy: an empty slot is filled; a different value from the user is applied at once,
logged and announced; a change the bot proposes waits for an explicit yes; an invalid value is
asked again with a hint; a new policy number is looked up again; a new claim type keeps shared
details, drops the old type's own, rebuilds the checklist and carries over documents still needed.

## 6. Orchestrator: `next_action(state)` in priority order

1. a confirmation is pending → ask for it
2. a slot is invalid → ask again with the hint
3. no policy number → ask for it
4. no claim type → ask, offering only the types the policy covers
5. not covered or not eligible → explain with the clause (quoted from the policy wording); a
   non-network hospital proposes reimbursement (needs a yes); otherwise offer a human
6. required details missing → ask for the next one (two yes/no questions together)
7. everything collected → build the checklist, carry over documents already reported
8. checklist exists → track documents until nothing required is missing

Questions (why, coverage, status), off-topic messages, injection attempts and greetings can come
at any step: they are answered first and the pending question follows, so no progress is lost.

```mermaid
stateDiagram-v2
  [*] --> GREETING
  GREETING --> COLLECTING
  COLLECTING --> CONFIRMING: bot proposes a change
  CONFIRMING --> COLLECTING: yes (switch) / no
  COLLECTING --> BLOCKED: not covered or not eligible
  BLOCKED --> COLLECTING: user corrects policy or claim type
  COLLECTING --> TRACKING_DOCS: checklist built
  TRACKING_DOCS --> TRACKING_DOCS: documents reported
  TRACKING_DOCS --> COLLECTING: correction rebuilds the checklist
  TRACKING_DOCS --> DONE: nothing required missing
  COLLECTING --> HANDOFF: human requested
  BLOCKED --> HANDOFF
  DONE --> [*]
```

## 7. Knowledge and rules

- `data/rules.yaml`: covers, slots (with the question and hint), a document catalogue (labels,
  short names, aliases, clauses) and one block per claim type: required cover, `ask_for`,
  eligibility checks, conditional documents (with the reason shown to the user), deadlines and the
  clause behind each rule. Adding a claim type is a data change.
- Eligibility checks: policy in force on the event date (period and cancellation), 30-day waiting
  period, network hospital, within trip dates, before departure, covered reason; reporting more
  than 48 hours late is flagged for review, not refused.
- Retrieval: BM25 (with a light stemmer) and `all-MiniLM-L6-v2` cosine similarity, fused by
  reciprocal rank (k = 60), filtered to the policy's line; answers quote the best sentence or the
  whole clause, always with its id.

## 8. Technology

Python 3.10 · Pydantic v2 · PyYAML · dateparser · rapidfuzz · rank-bm25 · sentence-transformers ·
transformers + accelerate (Qwen2.5-3B-Instruct, bfloat16, greedy) · openai SDK (Ollama/API) ·
SQLite · FastAPI + uvicorn · Gradio · pytest · ruff · GitHub Actions. No dialogue framework: the
tracker and orchestrator are our own, so every step is visible and testable.
