"""NLU entry point: text + context -> validated, normalised NLUResult.

Pipeline for one message:
  1. input guard: empty messages and prompt-injection attempts never reach the LLM;
  2. the LLM backend (hf or openai_compat) is asked for JSON. If the reply is not valid JSON
     or fails the schema, it is told what was wrong and asked once more (one retry);
  3. on a timeout, a backend error, or a second invalid reply, the rules extractor answers
     instead and the result is marked fallback_used (the bot then says it is in reduced mode);
  4. sanitise(): Pydantic validation; unknown slot names, document ids and claim types are
     dropped with a warning instead of failing the whole parse;
  5. grounding: a policy number must appear in the user's own words (a model must not
     "fix" MOT-2026-158 into MOT-2026-0158);
  6. normalise: dates, amounts, yes/no and enums become canonical values; values that don't
     parse are reported in invalid_slots so the bot can re-ask with a hint.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from pydantic import ValidationError
from rapidfuzz import fuzz, process

from claimcheck.config import Settings
from claimcheck.domain.policy_service import PolicyService
from claimcheck.domain.retriever import tokenize
from claimcheck.domain.rules_engine import RulesEngine
from claimcheck.nlu.backends.base import BackendError, BackendTimeout, InvalidJSON, LLMBackend, extract_json
from claimcheck.nlu.backends.rules import DATE_RE, INJECTION, LOOSE_POLICY_RE, POLICY_RE, RulesExtractor
from claimcheck.nlu.normalise import find_amounts, normalise_slots, parse_amount, parse_bool
from claimcheck.nlu.prompt import RETRY_MESSAGE, PromptBuilder
from claimcheck.nlu.schema import Intent, NLUContext, NLUResult, RawNLU, llm_json_schema

log = logging.getLogger(__name__)

_LEADING_YES = re.compile(
    r"^\W*(yes|yeah|yep|yup|sure|ok|okay|alright|fine|go ahead|please do|do it|do that)\b", re.I
)
_LEADING_NO = re.compile(r"^\W*(no|nope|nah|don'?t|do not|never|not now|leave it|keep it)\b", re.I)


def leading_yes_no(text: str) -> bool | None:
    """The answer to a yes/no question is how the reply starts ("no, don't switch", "yes, and
    ..."); a reply of up to four words without a leading yes or no is read as a whole."""
    if _LEADING_NO.search(text):
        return False
    if _LEADING_YES.search(text):
        return True
    return parse_bool(text) if len(text.split()) <= 4 else None


# Words too generic to show that a message names a particular document.
_GENERIC_DOC_WORDS = frozenset(
    tokenize("copy completed final stage needed proceed document documents original form details")
)


class NLU:
    def __init__(
        self,
        engine: RulesEngine,
        backend: LLMBackend | None = None,
        timeout_s: float = 8.0,
        history_turns: int = 6,
        startup_error: str | None = None,
        short_answer_fast_path: bool = True,
    ):
        self.engine = engine
        self.short_answer_fast_path = short_answer_fast_path  # the NLU evaluation can switch it off
        self.backend = backend
        self.timeout_s = timeout_s
        self.startup_error = startup_error  # why the configured LLM backend isn't available
        self.rules_extractor = RulesExtractor(engine)
        self.prompts = PromptBuilder(engine, history_turns=history_turns)
        self.slot_types = {
            name: {"type": spec.type, "values": spec.values} for name, spec in engine.rules.slots.items()
        }
        self.claim_types = engine.claim_type_ids()
        self.document_ids = engine.document_ids()
        self.schema = llm_json_schema(self.claim_types, self.document_ids, list(self.slot_types))

    @property
    def backend_name(self) -> str:
        return self.backend.name if self.backend else "rules"

    @property
    def degraded(self) -> bool:
        """True when an LLM backend was configured but could not be loaded."""
        return self.startup_error is not None

    def parse(self, text: str, ctx: NLUContext) -> NLUResult:
        start = time.perf_counter()
        text = text or ""
        guarded = self._guarded(text)
        if self.backend is None or guarded:
            result = self._rules(text, ctx)
        else:
            result = self._short_answer(text, ctx) or self._llm(text, ctx)
        if guarded:
            result.warnings.append("input_guard:injection" if INJECTION.search(text) else "input_guard:empty")
        result.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return result

    # Backends --------------------------------------------------------------------------------

    @staticmethod
    def _guarded(text: str) -> bool:
        """Input guardrail: nothing to understand, or an attempt to steer the model."""
        return not re.search(r"[A-Za-z0-9]", text) or bool(INJECTION.search(text))

    def _short_answer(self, text: str, ctx: NLUContext) -> NLUResult | None:
        """Fast path: the bot just asked for one detail and the reply is a few words that the
        rules extractor reads as exactly that answer ("not yet", "yes", "14th December"). Use it
        without calling the LLM: faster, deterministic, and immune to the model misreading a
        two-word reply. Anything else (or more) goes to the LLM as usual."""
        if not self.short_answer_fast_path or len(text.split()) > 4:
            return None
        if ctx.pending_confirmation:
            result = self._rules(text, ctx)
            if result.intent in (Intent.confirm, Intent.deny):
                result.warnings.append("short_answer:rules_fast_path")
                return result
            return None
        if not ctx.expected_slot:
            return None
        result = self._rules(text, ctx)
        if result.intent != Intent.provide_info or set(result.slots) != {ctx.expected_slot}:
            return None
        result.warnings.append("short_answer:rules_fast_path")
        return result

    def _rules(self, text: str, ctx: NLUContext) -> NLUResult:
        return self.finish(self.rules_extractor.extract(text, ctx), ctx, backend="rules", text=text)

    def _llm(self, text: str, ctx: NLUContext) -> NLUResult:
        backend = self.backend
        messages = self.prompts.build(text, ctx)
        tokens_in = tokens_out = 0
        error: str | None = None
        first_valid: bool | None = None
        attempts = 0
        for attempt in (1, 2):
            attempts = attempt
            try:
                reply = backend.complete_json(messages, self.schema, self.timeout_s)
            except BackendTimeout as exc:
                error = f"timeout: {exc}"
                break  # no retry: the time budget is already spent
            except BackendError as exc:
                error = f"backend error: {exc}"
                break
            tokens_in += reply.tokens_in or 0
            tokens_out += reply.tokens_out or 0
            try:
                result = self.finish(extract_json(reply.text), ctx, backend=backend.name, text=text)
            except (InvalidJSON, ValidationError) as exc:
                error = f"invalid output: {_short(exc)}"
                if first_valid is None:
                    first_valid = False
                messages = [
                    *messages,
                    {"role": "assistant", "content": reply.text},
                    {"role": "user", "content": RETRY_MESSAGE.format(error=_short(exc))},
                ]
                continue
            if first_valid is None:
                first_valid = True
            self._cross_check_claim_type(result, text, ctx)
            self._cross_check_slots(result, text, ctx)
            self._recheck_correction(result, ctx)
            self._check_yes_no(result, text, ctx)
            result.model = backend.model
            result.attempts = attempts
            result.json_valid_first_try = first_valid
            result.tokens_in, result.tokens_out = tokens_in or None, tokens_out or None
            return result

        log.warning("LLM backend %s failed (%s); falling back to rules", backend.name, error)
        result = self._rules(text, ctx)
        result.fallback_used = True
        result.error = error
        result.model = backend.model
        result.attempts = attempts
        result.json_valid_first_try = first_valid
        result.tokens_in, result.tokens_out = tokens_in or None, tokens_out or None
        return result

    # Shared post-processing (used by every backend) ------------------------------------------

    def sanitise(self, raw: dict[str, Any]) -> tuple[RawNLU, list[str]]:
        """Validate the backend's dict. Raises ValidationError only if the core shape is wrong
        (e.g. an unknown intent); unknown slots/documents are dropped with a warning."""
        parsed = RawNLU.model_validate(raw)
        warnings: list[str] = []

        slots: dict[str, Any] = {}
        for name, value in parsed.slots.items():
            if name not in self.slot_types:
                mapped = self._map_slot_name(name)
                if mapped is None or mapped in parsed.slots:
                    warnings.append(f"dropped unknown slot {name!r}")
                    continue
                warnings.append(f"slot {name!r} read as {mapped!r}")
                name = mapped
            if name == "claim_type" and value is not None:
                mapped = self._map_claim_type(str(value))
                if mapped is None:
                    warnings.append(f"dropped unknown claim type {value!r}")
                    continue
                value = mapped
            slots[name] = value

        docs = []
        for doc in parsed.documents_provided:
            if doc in self.document_ids:
                docs.append(doc)
            else:
                warnings.append(f"dropped unknown document {doc!r}")

        about = parsed.about if parsed.about else None
        return parsed.model_copy(
            update={"slots": slots, "documents_provided": docs, "about": about}
        ), warnings

    def finish(
        self, raw: dict[str, Any], ctx: NLUContext, backend: str, text: str | None = None
    ) -> NLUResult:
        parsed, warnings = self.sanitise(raw)
        raw_slots = dict(parsed.slots)
        docs = list(dict.fromkeys(parsed.documents_provided))
        # The rules extractor only ever reads values out of the text, so grounding applies to LLMs.
        if text is not None and backend != "rules":
            warnings += self._ground(raw_slots, text, ctx)  # first: may move a value to the expected slot
            warnings += self._drop_other_line_slots(raw_slots, ctx)
            docs, doc_warnings = self._ground_documents(parsed.intent, docs, text)
            warnings += doc_warnings
        slots, failed = normalise_slots(raw_slots, self.slot_types, ctx.today)
        if "policy_number" in slots:
            slots["policy_number"] = PolicyService.normalise(slots["policy_number"])
        intent = self._intent_for_state(parsed.intent, slots, ctx, warnings)
        return NLUResult(
            intent=intent,
            slots=slots,
            invalid_slots=failed,
            documents_provided=docs,
            about=parsed.about,
            confidence=parsed.confidence,
            backend=backend,
            warnings=warnings,
            raw=raw,
        )

    def _ground(self, slots: dict[str, Any], text: str, ctx: NLUContext) -> list[str]:  # noqa: C901
        """Values an LLM returns must come from the user's own words (small models copy values
        from the prompt, convert dates themselves, or fill slots nobody mentioned).

        1. Policy number: keep the one the user typed; never a "fixed" (UC3) or invented one.
        2. Short answer to the question just asked ("14th December", "not yet"): keep only the
           expected slot (moving a same-type value into it), plus claim type and policy number.
        3. Dates: if the model rewrote the date ("2025-12-14" for "14th December") and the
           message has exactly one date phrase, use the user's phrase; our parser does the maths.
        4. Dates, amounts and hospital names must share a word or number with the message.
        Yes/no answers, enums and claim types can't be checked against the text and are kept.
        """
        warnings: list[str] = []
        types = {k: v["type"] for k, v in self.slot_types.items()}

        value = slots.get("policy_number")
        if value:
            typed = POLICY_RE.search(text) or (
                LOOSE_POLICY_RE.search(text) if ctx.expected_slot == "policy_number" else None
            )
            typed_value = typed.group(0).strip() if typed else None
            if typed_value and PolicyService.normalise(typed_value) != PolicyService.normalise(str(value)):
                slots["policy_number"] = typed_value
                warnings.append(f"policy number {value!r} replaced by the typed {typed_value!r}")
            elif not typed_value:
                del slots["policy_number"]
                warnings.append(f"dropped policy number {value!r}: not in the user's message")

        expected = ctx.expected_slot
        short_reply = len(text.split()) <= 6
        if expected in types and short_reply:
            if expected not in slots:
                same = [k for k in slots if types.get(k) == types[expected]]
                if len(same) == 1:
                    slots[expected] = slots.pop(same[0])
                    warnings.append(f"moved {same[0]} to the expected slot {expected}")
            if len(text.split()) <= 3:  # "not yet", "14th December": nothing else can be in there
                for k in [k for k in slots if k not in (expected, "policy_number")]:
                    warnings.append(f"dropped {k}: the message is a short answer about {expected}")
                    del slots[k]

        low = text.lower()
        # Spell-correct first, so "yestrday" still counts as a date phrase.
        phrases = [m.group(0) for m in DATE_RE.finditer(self.rules_extractor.spellfix(text))]
        for k in [k for k in slots if types.get(k) == "date"]:
            if str(slots[k]).lower() in low or (short_reply and k == expected):
                continue
            if len(phrases) == 1:
                warnings.append(f"{k}: used the user's words {phrases[0]!r} instead of {slots[k]!r}")
                slots[k] = phrases[0]
            elif not phrases:  # e.g. "right now" or a year inside a policy number is not a date
                warnings.append(f"dropped {k}={slots[k]!r}: the message gives no date")
                del slots[k]

        short_answer = len(text.split()) <= 6
        for k in list(slots):
            if types.get(k) not in ("date", "amount", "hospital") or slots[k] is None:
                continue
            if short_answer and k == expected:
                continue
            if types.get(k) == "amount":
                value = parse_amount(slots[k])
                if value is not None and value not in {v for v, _ in find_amounts(text)}:
                    warnings.append(f"dropped {k}={slots[k]!r}: no such amount in the user's message")
                    del slots[k]
                continue
            tokens = [
                t for t in re.findall(r"[a-z0-9]+", str(slots[k]).lower()) if len(t) >= 2 or t.isdigit()
            ]
            if tokens and not any(t in low for t in tokens):
                warnings.append(f"dropped {k}={slots[k]!r}: not in the user's message")
                del slots[k]
        return warnings

    def _cross_check_claim_type(self, result: NLUResult, text: str, ctx: NLUContext) -> None:
        """Small models sometimes label a message as a correction but leave out the new claim type
        ("it wasn't an accident, it was stolen"). If the LLM gave no claim type and the rules
        extractor finds a clear, non-negated one that differs from the current claim type, use it.
        The LLM's own claim type is never overridden. Logged as a warning for the traces."""
        if "claim_type" in result.slots or ctx.pending_confirmation:
            return  # a pending yes/no decides the claim type; the LLM's own choice is never overridden
        if ctx.expected_slot and ctx.expected_slot != "claim_type" and len(text.split()) <= 6:
            return  # a short answer only answers the question that was asked
        ct = self.rules_extractor.extract(text, ctx)["slots"].get("claim_type")
        line = ctx.line or {"HLT": "health", "MOT": "motor", "TRV": "travel"}.get(
            str(result.slots.get("policy_number", ""))[:3].upper()
        )
        if ct and ct != ctx.claim_type and (line is None or ct.startswith(line + ".")):
            result.slots["claim_type"] = ct
            result.warnings.append(f"claim_type {ct} from the rules cross-check")

    # Slots whose values patterns read reliably: if the LLM leaves one out, the rules may fill it.
    PATTERN_SLOT_TYPES = ("policy_number", "date", "amount", "hospital")

    def _cross_check_slots(self, result: NLUResult, text: str, ctx: NLUContext) -> None:
        """Fill gaps, never override: a policy number, date, amount or hospital that the rules
        extractor finds but the LLM left out is added (and logged)."""
        rules = self.finish(self.rules_extractor.extract(text, ctx), ctx, backend="rules", text=text)
        for name, value in rules.slots.items():
            kind = self.slot_types.get(name, {}).get("type")
            if (
                kind in self.PATTERN_SLOT_TYPES
                and name not in result.slots
                and name not in result.invalid_slots
            ):
                if any(self.slot_types.get(k, {}).get("type") == kind == "date" for k in result.slots):
                    continue  # the LLM placed a date already; don't add a second reading of it
                result.slots[name] = value
                result.warnings.append(f"{name} from the rules cross-check")

    def _recheck_correction(self, result: NLUResult, ctx: NLUContext) -> None:
        """The cross-checks run after the intent was checked against the state. If the LLM called
        the message a correction and a cross-check has since added a changed value (UC2: the new
        claim type), it is a correction after all."""
        try:
            llm_intent = Intent(result.raw.get("intent"))
        except ValueError:
            return
        demoted = llm_intent == Intent.correct_info and result.intent == Intent.provide_info
        if demoted and self._intent_for_state(llm_intent, result.slots, ctx, []) == Intent.correct_info:
            result.intent = Intent.correct_info
            result.warnings.append("intent correct_info kept: a cross-checked value changed")

    @staticmethod
    def _check_yes_no(result: NLUResult, text: str, ctx: NLUContext) -> None:
        """Agreeing to a change must be explicit (UC5). While a proposal is pending, a clear yes or
        no in the message decides, even if the LLM read it the other way ("no, don't switch")."""
        if not ctx.pending_confirmation:
            return
        answer = leading_yes_no(text)
        if answer is None:
            return
        decided = Intent.confirm if answer else Intent.deny
        if result.intent in (Intent.confirm, Intent.deny, Intent.provide_info) and result.intent != decided:
            result.warnings.append(f"intent {result.intent.value} read as {decided.value}: the user said "
                                   f"{'yes' if answer else 'no'}")  # fmt: skip
            result.intent = decided

    @staticmethod
    def _intent_for_state(
        intent: Intent, slots: dict[str, Any], ctx: NLUContext, warnings: list[str]
    ) -> Intent:
        """Intents that only make sense in some states are checked against the state:
        * confirm / deny without a pending proposal are just answers (provide_info);
        * a "correction" that changes nothing already known is just new information."""
        new = intent
        if intent in (Intent.confirm, Intent.deny) and not ctx.pending_confirmation and slots:
            new = Intent.provide_info
        elif intent == Intent.correct_info:
            known = dict(ctx.known_slots)
            if ctx.claim_type:
                known.setdefault("claim_type", ctx.claim_type)
            if not any(k in known and known[k] != v for k, v in slots.items()):
                new = Intent.provide_info
        if new != intent:
            warnings.append(f"intent {intent.value} read as {new.value} for the current state")
        return new

    def _drop_other_line_slots(self, slots: dict[str, Any], ctx: NLUContext) -> list[str]:
        """A health claim has no 'is the vehicle drivable?'. Once the policy line is known (from
        the state, the claim type or the policy number), slots of other lines are dropped."""
        line = ctx.line
        if not line and slots.get("policy_number"):
            line = {"HLT": "health", "MOT": "motor", "TRV": "travel"}.get(
                str(slots["policy_number"])[:3].upper()
            )
        claim_type = slots.get("claim_type")
        warnings = []
        if line and isinstance(claim_type, str) and not claim_type.startswith(line + "."):
            # A travel policy can't have a health claim: the policy decides, not the model.
            del slots["claim_type"]
            warnings.append(f"dropped claim_type {claim_type}: not a {line} claim type")
        if not line and isinstance(claim_type, str) and "." in claim_type:
            line = claim_type.split(".")[0]
        if not line:
            return warnings
        allowed = {"policy_number", "claim_type"}
        for ct in self.engine.claim_type_ids(line):
            allowed.update(self.engine.required_slots(ct))
        dropped = [k for k in slots if k not in allowed]
        for k in dropped:
            del slots[k]
        return warnings + [f"dropped {k}: not a {line} detail" for k in dropped]

    def _ground_documents(self, intent: Intent, docs: list[str], text: str) -> tuple[list[str], list[str]]:
        """A document counts as provided only for statements (not questions), and only if the
        message names it: some word of its label or aliases appears in the text."""
        if not docs:
            return [], []
        statements = (
            Intent.report_documents,
            Intent.provide_info,
            Intent.correct_info,
            Intent.confirm,
            Intent.ask_status,
        )
        if intent not in statements:
            return [], [f"ignored documents {docs}: intent {intent.value} does not report documents"]
        said = set(tokenize(text))
        kept, warnings = [], []
        for doc in docs:
            spec = self.engine.rules.documents[doc]
            words = set(tokenize(" ".join([spec.label, *spec.aliases]))) - _GENERIC_DOC_WORDS
            if words & said:
                kept.append(doc)
            else:
                warnings.append(f"dropped document {doc!r}: not named in the message")
        return kept, warnings

    def _map_slot_name(self, name: str) -> str | None:
        """A near-miss slot name ("third_party_injured") maps only if clearly closest to one slot."""
        best = process.extract(name.lower(), list(self.slot_types), scorer=fuzz.ratio, limit=2)
        if best and best[0][1] >= 85 and (len(best) == 1 or best[0][1] - best[1][1] >= 5):
            return best[0][0]
        return None

    def _map_claim_type(self, value: str) -> str | None:
        """Accept 'motor.theft' and also unambiguous short forms an LLM might write ('theft')."""
        v = value.strip().lower().replace(" ", "_").replace("-", "_")
        if v in self.claim_types:
            return v
        matches = [ct for ct in self.claim_types if ct.split(".", 1)[1] == v or ct.replace(".", "_") == v]
        if len(matches) == 1:
            return matches[0]
        # A near-miss spelling ("motor.thief") maps only if it is clearly closest to one id.
        best = process.extract(v.replace("_", "."), self.claim_types, scorer=fuzz.ratio, limit=2)
        if best and best[0][1] >= 85 and (len(best) == 1 or best[0][1] - best[1][1] >= 5):
            return best[0][0]
        return None


def build_nlu(settings: Settings, engine: RulesEngine) -> NLU:
    """Create the NLU for the configured backend. If that backend can't be loaded (no GPU
    libraries, model download failed), run on the rules backend and record why."""
    backend: LLMBackend | None = None
    error: str | None = None
    try:
        if settings.backend == "hf":
            from claimcheck.nlu.backends.hf import HFBackend

            backend = HFBackend(
                settings.hf_model_id,
                revision=settings.hf_model_revision,
                dtype=settings.hf_dtype,
                max_new_tokens=settings.llm_max_new_tokens,
            )
        elif settings.backend == "openai_compat":
            from claimcheck.nlu.backends.openai_compat import OpenAICompatBackend

            backend = OpenAICompatBackend(
                settings.openai_base_url,
                settings.openai_api_key,
                settings.openai_model,
                max_tokens=settings.llm_max_new_tokens,
            )
    except Exception as exc:  # ImportError, OSError (download), CUDA errors, ...
        error = f"{settings.backend} backend unavailable: {type(exc).__name__}: {exc}"
        log.warning("%s; using the rules backend", error)
    return NLU(
        engine,
        backend=backend,
        timeout_s=settings.llm_timeout_s,
        history_turns=settings.llm_history_turns,
        startup_error=error,
    )


def _short(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        return f"{'.'.join(str(x) for x in first['loc'])}: {first['msg']}"
    return str(exc)[:200]


__all__ = ["NLU", "NLUContext", "NLUResult", "Intent", "ValidationError", "build_nlu"]
