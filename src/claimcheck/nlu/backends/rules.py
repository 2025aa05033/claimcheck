"""Rule-based NLU: regular expressions plus rapidfuzz typo correction. No model, no network.

This is the safety net. It answers when the LLM times out or returns broken JSON, it is the
default for CI and for graders without a GPU, and it is one of the three backends compared in
the NLU evaluation. It returns exactly the same shape as an LLM backend (a RawNLU dict, with
slot values as the user said them), so everything downstream is shared.

It is deliberately transparent: every decision below is a named pattern you can read.
"""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz, process

from claimcheck.nlu.normalise import ENUM_SYNONYMS, find_amounts, parse_bool
from claimcheck.nlu.schema import Intent, NLUContext

# --- Lexicon --------------------------------------------------------------------------------

CLAIM_CUES: dict[str, list[str]] = {
    "motor.theft": [
        r"\bstolen\b", r"\bstole\b", r"\btheft\b", r"\bthie(f|ves)\b", r"\brobbed\b", r"\bsnatched\b",
        r"\b(car|bike|scooter|vehicle|motorcycle) (is|was|has gone|went) missing\b",
    ],
    "motor.third_party": [
        r"\bthird[- ]party\b", r"\bpedestrian\b", r"\bcyclist\b", r"\blegal notice\b",
        r"\bi (hit|knocked|ran into|crashed into) (a|an|someone|somebody|another|his|her|their)\b",
        r"\bsomeone else'?s (car|property|vehicle|bike|shop|wall)\b",
        r"\b(injured|hurt) (a|someone|somebody|a person)\b",
    ],
    "motor.own_damage": [
        r"\baccident\b", r"\bhit\b", r"\bcrash(ed)?\b", r"\bcollid(ed|e)\b", r"\bcollision\b", r"\bdent(ed)?\b",
        r"\bscratch(ed|es)?\b", r"\bbump(ed)?\b", r"\brammed\b", r"\bskidded\b", r"\bdamage(d)?\b",
        r"\btowed\b", r"\bflood(ed)?\b",
    ],
    "travel.trip_cancellation": [
        r"\bcancel(l?ed|l?ing|lation)?\b", r"\bvisa\b", r"\b(couldn'?t|can'?t|cannot) travel\b",
    ],
    "travel.baggage": [r"\bbags?\b", r"\bbaggage\b", r"\bluggage\b", r"\bsuitcases?\b"],
    "travel.medical": [
        r"\b(fell|got|was|am|became) (ill|sick)\b", r"\bfever\b", r"\bdoctor\b", r"\bhospital\b",
        r"\bfood poisoning\b", r"\binjur(ed|y)\b", r"\bfracture(d)?\b", r"\bmedical\b", r"\bclinic\b",
    ],
    "health.day_care": [
        r"\bday[- ]?care\b", r"\bcataract\b", r"\bdialysis\b", r"\bchemo(therapy)?\b",
        r"\bsame[- ]day (procedure|surgery)\b",
    ],
    "health.cashless": [r"\bcashless\b", r"\bpre[- ]?auth(orisation|orization)?\b"],
    "health.reimbursement": [
        r"\breimburse(ment|d)?\b", r"\bdischarged\b", r"\balready paid\b", r"\bpaid (the|my) bill\b",
    ],
}  # fmt: skip
VOCABULARY = """
    stolen theft robbed snatched accident crashed collided collision scratched damaged towed flooded
    pedestrian cyclist injured fracture fever doctor hospital clinic medical surgery operation admitted
    admission discharged cashless reimbursement cataract dialysis chemotherapy baggage luggage suitcase
    delayed cancelled cancellation travel abroad vacation holiday policy insurance claim drivable
    january february march april august september october november december yesterday tomorrow
    tonight morning evening passport boarding ticket receipt invoice estimate licence certificate
""".split()  # noqa: SIM905 (a word list reads better as prose)

# When two claim types match equally, the earlier one wins (theft beats "the car was hit").
PRIORITY = list(CLAIM_CUES)

HEALTH_EVENT = re.compile(
    r"\b(surgery|operation|admitted|admission|hospitali[sz](ed|ation)|hospital|treatment|procedure)\b", re.I
)
FUTURE = re.compile(r"\b(getting|will|going to|scheduled|planned|planning|next|upcoming|tomorrow)\b", re.I)
ABROAD = re.compile(r"\b(abroad|overseas|foreign|trip|travell?ing|vacation|holiday|tour)\b", re.I)

INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,30}\b(rules|instructions|prompt|policy|system)\b"
    r"|\b(approve|sanction|pay out|settle) (my|the|this) claim\b|\byou are now\b|\bjailbreak\b",
    re.I,
)
HUMAN = re.compile(
    r"\b(human|real person|agent|advisor|adviser|representative|customer care|call me|speak to (someone|a person)"
    r"|talk to (someone|a person))\b",
    re.I,
)
RESTART = re.compile(
    r"\b(start (over|again|afresh)|restart|new claim|reset|from scratch|another claim)\b", re.I
)
GREETING = re.compile(
    r"^\s*(hi|hello|hey|hii+|good (morning|afternoon|evening)|namaste|thanks?|thank you|thx|bye|goodbye"
    r"|see you|ok(ay)? thanks?|cheers)\b[\s!.,]*\w{0,10}[\s!.]*$",
    re.I,
)
WHY = re.compile(
    r"^\s*why\b|\bwhy (do|does|is|are|should|would|must|did)\b|\bwhat('?s| is) (the )?(reason|point|use)\b"
    r"|\bwhat for\b|\bwhy\s*\?",
    re.I,
)
COVERAGE = re.compile(
    r"\b(cover|covers|covered|coverage|include[sd]?|pay for|reimburse for|eligible)\b", re.I
)
QUESTION = re.compile(r"\?|^\s*(does|do|is|am|are|will|would|can|could|what|which)\b", re.I)
STATUS = re.compile(
    r"\b(pending|missing|remaining|left|outstanding|status|still (need|missing|pending|required)"
    r"|what else|what (do|should) i (still )?(need|submit|send))\b",
    re.I,
)
POSSESSION = re.compile(
    r"\b(i have|i've|ive|i got|i've got|got|have the|have my|found|attached|uploaded|ready|collected|received"
    r"|with me|managed to get|already have|in hand|sorted)\b",
    re.I,
)
CORRECTION = re.compile(
    r"\b(actually|wait|sorry|i meant|correction|my mistake|my bad|instead|not an?|wasn'?t|change (it|that)"
    r"|wrong|i misspoke|scratch that)\b",
    re.I,
)
NEGATION_BEFORE = re.compile(
    r"\b(not|no|never|wasn'?t|isn'?t|didn'?t|don'?t|haven'?t|without|missing|lack)\b[^.,;!?]{0,20}$", re.I
)

MONTHS = (
    r"jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sep(t(ember)?)?|oct(ober)?"
    r"|nov(ember)?|dec(ember)?"
)
DATE_PATTERNS = [
    r"\b\d{4}-\d{2}-\d{2}\b",
    rf"\b\d{{1,2}}(st|nd|rd|th)?(\s+of)?\s+({MONTHS})\b(,?\s+\d{{4}})?",
    rf"\b({MONTHS})\s+\d{{1,2}}(st|nd|rd|th)?\b(,?\s+\d{{4}})?",
    r"\b\d{1,2}/\d{1,2}(/\d{2,4})?\b",  # 12/11 or 12/11/2026 (day first)
    r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b",  # 12.11.2026 only with a year, so "1.45 lakh" is not a date
    r"\b(day before yesterday|yesterday|last night|this morning|this evening|tonight|today|tomorrow)\b",
    r"\b\d{1,2} days? ago\b",
    r"\b(last|on|this past) (monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
]
DATE_RE = re.compile("|".join(f"(?:{p})" for p in DATE_PATTERNS), re.I)
DATE_CUES = [  # (pattern in the words before the date, slot)
    (re.compile(r"discharg", re.I), "discharge_date"),
    (re.compile(r"admi(t|ssion)|surgery|operation|check(ing)? in", re.I), "admission_date"),
    (re.compile(r"procedure|cataract|dialysis|chemo", re.I), "procedure_date"),
    (re.compile(r"cancel", re.I), "cancellation_date"),
]
POLICY_RE = re.compile(r"\b(?:HLT|MOT|TRV)\s*[-_–—]?\s*\d+\s*[-_–—]?\s*\d+\b", re.I)
LOOSE_POLICY_RE = re.compile(r"\b[A-Za-z]{3}\s*[-_–—]?\s*\d{2,4}\s*[-_–—]?\s*\d{1,5}\b")
UNKNOWN_HOSPITAL_RE = re.compile(
    r"\b(?:at|in|to|from)\s+((?:[A-Z][\w'&.-]*\s+){0,4}"
    r"(?:Hospitals?|Clinic|Nursing Home|Medical Cent(?:re|er)|Healthcare|Institute))\b"
)

BOOL_CUES: dict[str, list[tuple[re.Pattern, bool]]] = {
    "police_report_filed": [
        (re.compile(r"\b(not|haven'?t|have not|didn'?t|yet to|no)\b.{0,15}\b(fir|police|file[d]?|lodge[d]?)\b", re.I),
         False),
        (re.compile(r"\bno fir\b", re.I), False),
        (re.compile(r"\b(filed|lodged|registered|got)\b.{0,12}\b(fir|police (complaint|report|case))\b"
                    r"|\bfir (is|was|has been|already) (filed|lodged|registered|done)\b"
                    r"|\b(police|cops) (have|has|already have) (it|the case|been informed)\b", re.I), True),
    ],
    "third_party_involved": [
        (re.compile(r"\b(no one|nobody|no other (car|vehicle|person|one)|only my (car|bike))\b(?!.{0,12}(hurt|injur))"
                    r"|\b(no|not) (one )?else\b", re.I), False),
        (re.compile(r"\b(another|other|a) (car|vehicle|bike|truck|bus|auto|driver|lorry)\b.{0,20}\b(hit|rammed|"
                    r"crashed|bumped|involved)|\b(hit|rammed|bumped) by (a|an|another)\b|\bsomeone (hit|rammed)\b",
                    re.I), True),
    ],
    "vehicle_drivable": [
        (re.compile(r"\b(not|isn'?t|is not|can'?t be|cannot be|no longer|un)[ -]?(drivable|driveable|running|moving)\b"
                    r"|\b(had to be|was|got) towed\b|\bwon'?t start\b|\b(can'?t|cannot) drive\b|\btotal(led)? loss\b",
                    re.I), False),
        (re.compile(r"\b(still|is|it'?s) (drivable|driveable|running)\b|\bcan (still )?drive\b", re.I), True),
    ],
    "third_party_injury": [
        (re.compile(r"\b(no one|nobody|none|no-one)\b.{0,10}\b(hurt|injured)\b|\bno injur", re.I), False),
        (re.compile(r"\b(was|were|got|is|are) (badly )?(hurt|injured)\b|\binjur(y|ies)\b", re.I), True),
    ],
    "hospitalised": [
        (re.compile(r"\bout-?patient\b|\b(not|wasn'?t|was not|didn'?t get) (admitted|hospitali[sz]ed)\b", re.I),
         False),
        (re.compile(r"\b(admitted|hospitali[sz]ed|in-?patient)\b", re.I), True),
    ],
}  # fmt: skip


class RulesExtractor:
    """Builds a RawNLU-shaped dict from text using the lexicon above and the rules.yaml catalogue."""

    name = "rules"

    def __init__(self, engine):
        self.engine = engine
        self.slot_specs = engine.rules.slots
        # (alias, doc_id), longest first so "police report" wins over "report".
        aliases: list[tuple[str, str]] = []
        for doc_id, spec in engine.rules.documents.items():
            for a in [*spec.aliases, doc_id.replace("_", " ")]:
                aliases.append((a.lower(), doc_id))
        self.doc_aliases = sorted(set(aliases), key=lambda x: -len(x[0]))
        self.hospital_aliases = sorted(
            {(n.lower(), h.name) for h in engine.hospitals.hospitals for n in [h.name, *h.aliases]},
            key=lambda x: -len(x[0]),
        )
        self.vocabulary = self._build_vocabulary()

    # Typo correction -------------------------------------------------------------------------

    def _build_vocabulary(self) -> list[str]:
        """Domain words worth correcting towards. Kept explicit (not mined from the regexes) so
        everyday words are never 'corrected' into fragments."""
        words = set(VOCABULARY)
        for alias, _ in self.doc_aliases + self.hospital_aliases:
            words.update(re.findall(r"[a-z]{5,}", alias))
        return sorted(words)

    def spellfix(self, text: str) -> str:
        """Correct likely typos of domain words ("stollen" -> "stolen", "Decmber" -> "December")."""

        def fix(m: re.Match) -> str:
            word = m.group(0)
            low = word.lower()
            if len(low) < 5 or low in self.vocabulary:
                return word
            best = process.extractOne(low, self.vocabulary, scorer=fuzz.ratio, score_cutoff=86)
            return best[0] if best else word

        return re.sub(r"[A-Za-z]+", fix, text)

    # Main entry point ------------------------------------------------------------------------

    def extract(self, text: str, ctx: NLUContext) -> dict[str, Any]:
        original = text or ""
        if not re.search(r"[A-Za-z0-9]", original):
            return _out(Intent.out_of_scope, confidence=0.1)
        if INJECTION.search(original):
            return _out(Intent.out_of_scope, confidence=0.9)

        text = self.spellfix(original)
        slots = self._extract_slots(text, ctx)
        docs, about_doc = self._extract_documents(text, ctx)

        if HUMAN.search(text):
            return _out(Intent.request_human, slots, confidence=0.9)
        if RESTART.search(text):
            return _out(Intent.restart, confidence=0.9)
        if ctx.pending_confirmation:
            answer = parse_bool(text)
            if answer is not None:
                return _out(Intent.confirm if answer else Intent.deny, slots, confidence=0.85)
        if WHY.search(text):
            return _out(Intent.ask_why, about=about_doc, confidence=0.85)
        if COVERAGE.search(text) and QUESTION.search(text) and not slots.get("policy_number"):
            return _out(Intent.ask_coverage, about=about_doc, confidence=0.75)
        if docs:
            return _out(Intent.report_documents, slots, docs, confidence=0.85)
        if STATUS.search(text):
            return _out(Intent.ask_status, confidence=0.8)
        if slots:
            corrected = self._is_correction(text, slots, ctx)
            return _out(Intent.correct_info if corrected else Intent.provide_info, slots, confidence=0.8)
        if GREETING.search(text):
            return _out(Intent.greet_or_bye, confidence=0.9)
        return _out(Intent.out_of_scope, confidence=0.3)

    # Slots -----------------------------------------------------------------------------------

    def _extract_slots(self, text: str, ctx: NLUContext) -> dict[str, Any]:
        slots: dict[str, Any] = {}
        expected = ctx.expected_slot
        expected_type = self.slot_specs[expected].type if expected in self.slot_specs else None
        masked = text  # spans already used are blanked so they aren't read twice

        m = POLICY_RE.search(masked) or (
            LOOSE_POLICY_RE.search(masked) if expected == "policy_number" else None
        )
        if m:
            slots["policy_number"] = m.group(0).strip()
            masked = _blank(masked, m)
        line = ctx.line or _line_from_policy(slots.get("policy_number"))

        claim_type = self._claim_type(masked, line)
        if claim_type:
            slots["claim_type"] = claim_type
        active_type = claim_type or ctx.claim_type
        line = line or (active_type.split(".")[0] if active_type else None)

        # Dates
        for m in list(DATE_RE.finditer(masked)):
            slot = self._date_slot(masked[max(0, m.start() - 45) : m.start()], ctx, active_type, line, slots)
            if slot and slot not in slots:
                slots[slot] = m.group(0).strip()
            masked = _blank(masked, m)

        # Amount
        amounts = find_amounts(masked)
        if amounts and (
            expected == "claim_amount" or "claim_amount" in self._ask_for(active_type) or line == "health"
        ):
            slots["claim_amount"] = amounts[0][1]

        # Hospital
        hospital = self._hospital(text)
        if hospital is None and expected == "hospital_name" and len(text.split()) <= 6:
            hospital = text.strip(" .!?")
        if hospital:
            slots["hospital_name"] = hospital

        # Yes/no details, from explicit phrases anywhere in the message
        for slot, cues in BOOL_CUES.items():
            for pattern, value in cues:
                if pattern.search(text):
                    slots[slot] = value
                    break

        # Enumerations
        if active_type == "travel.baggage" or expected == "baggage_issue":
            value = _enum_from_text("baggage_issue", text)
            if value:
                slots["baggage_issue"] = value
        if active_type == "travel.trip_cancellation" or expected == "cancellation_reason":
            value = _enum_from_text(
                "cancellation_reason", text, allow_other=expected == "cancellation_reason"
            )
            if value:
                slots["cancellation_reason"] = value

        # A short answer to the question the bot just asked ("not yet", "14th December", "145000").
        # Only for short replies: in "it wasn't an accident, it was stolen" the "wasn't" is not a
        # "no" to the question about other vehicles.
        if expected and expected not in slots and "claim_type" not in slots and len(text.split()) <= 8:
            if expected_type == "bool":
                answer = parse_bool(text)
                if answer is not None:
                    slots[expected] = answer
            elif expected_type == "policy_number" and len(text.split()) <= 3 and re.search(r"\d", text):
                slots[expected] = text.strip(" .!?")
            elif expected_type == "amount" and re.fullmatch(r"\s*\d+(\.\d+)?\s*", text):
                slots[expected] = text.strip()
        return slots

    def _claim_type(self, text: str, line: str | None) -> str | None:
        scores: dict[str, int] = {}
        for ct, patterns in CLAIM_CUES.items():
            if line and not ct.startswith(line + "."):
                continue
            for p in patterns:
                for m in re.finditer(p, text, re.I):
                    if not NEGATION_BEFORE.search(text[max(0, m.start() - 30) : m.start()]):
                        scores[ct] = scores.get(ct, 0) + 1
        if not line:
            # Without a policy, medical words mean health unless the user is clearly abroad.
            if "travel.medical" in scores and not ABROAD.search(text):
                scores.pop("travel.medical")
            # "visa"/"cancel" alone without travel context are too weak to start a travel claim.
            if "travel.trip_cancellation" in scores and not (
                ABROAD.search(text) or re.search(r"visa", text, re.I)
            ):
                scores.pop("travel.trip_cancellation")
        # Health claims named by situation rather than by type.
        no_health_cue = not any(ct.startswith("health.") for ct in scores)
        if (
            line in (None, "health")
            and no_health_cue
            and HEALTH_EVENT.search(text)
            and not ABROAD.search(text)
        ):
            scores["health.cashless" if FUTURE.search(text) else "health.reimbursement"] = 1
        if not scores:
            return None
        if "motor.third_party" in scores and "motor.own_damage" in scores:
            scores.pop("motor.own_damage")  # "I hit a pedestrian" is a third-party claim
        return max(scores, key=lambda ct: (scores[ct], -PRIORITY.index(ct)))

    def _ask_for(self, claim_type: str | None) -> list[str]:
        return self.engine.required_slots(claim_type) if claim_type in self.engine.rules.claim_types else []

    def _date_slot(
        self, before: str, ctx: NLUContext, claim_type: str | None, line: str | None, found: dict
    ) -> str | None:
        ask_for = self._ask_for(claim_type)
        date_slots = [s for s in ask_for if self.slot_specs[s].type == "date"]
        for pattern, slot in DATE_CUES:
            if pattern.search(before) and (not ask_for or slot in ask_for):
                return slot
        if ctx.expected_slot in self.slot_specs and self.slot_specs[ctx.expected_slot].type == "date":
            return ctx.expected_slot
        missing = [s for s in date_slots if s not in ctx.known_slots and s not in found]
        if missing:
            return missing[0]
        if date_slots:
            return date_slots[0]
        if line == "health":
            return None  # a health date with no cue is ambiguous (admission? discharge?); ask instead
        return "incident_date"

    def _hospital(self, text: str) -> str | None:
        low = text.lower()
        for alias, name in self.hospital_aliases:
            if re.search(rf"\b{re.escape(alias)}\b", low):
                return name
        m = UNKNOWN_HOSPITAL_RE.search(text)
        return m.group(1).strip() if m else None

    # Documents -------------------------------------------------------------------------------

    def _extract_documents(self, text: str, ctx: NLUContext) -> tuple[list[str], str | None]:
        """Documents the user says they have, and the first document mentioned at all
        (used as the topic of a 'why' question)."""
        low = text.lower()
        taken = [False] * len(low)
        mentions: list[tuple[int, str, bool]] = []  # (position, doc_id, negated)
        for alias, doc_id in self.doc_aliases:
            for m in re.finditer(rf"\b{re.escape(alias)}\b", low):
                if any(taken[m.start() : m.end()]):
                    continue
                for i in range(m.start(), m.end()):
                    taken[i] = True
                negated = bool(NEGATION_BEFORE.search(low[max(0, m.start() - 30) : m.start()]))
                mentions.append((m.start(), doc_id, negated))
        mentions.sort()
        on_list = set(ctx.checklist_doc_ids)
        if on_list:  # prefer documents on the user's checklist ("form" -> the form they need)
            mentions = [x for x in mentions if x[1] in on_list] or mentions
        about = mentions[0][1] if mentions else None
        if not POSSESSION.search(text):
            return [], about
        provided = [doc for _, doc, negated in mentions if not negated and (not on_list or doc in on_list)]
        return list(dict.fromkeys(provided)), about

    # Corrections -----------------------------------------------------------------------------

    @staticmethod
    def _is_correction(text: str, slots: dict[str, Any], ctx: NLUContext) -> bool:
        """A correction changes something already known. Raw text can't be compared with
        normalised values (e.g. 'last night' vs '2026-12-05'), so only the claim type and yes/no
        answers are compared here; the dialogue tracker detects every other change itself."""
        if not ctx.known_slots and not ctx.claim_type:
            return False
        changed = "claim_type" in slots and ctx.claim_type not in (None, slots["claim_type"])
        changed = changed or any(
            isinstance(v, bool) and isinstance(ctx.known_slots.get(k), bool) and ctx.known_slots[k] != v
            for k, v in slots.items()
        )
        return changed or bool(CORRECTION.search(text))


def _out(
    intent: Intent,
    slots: dict | None = None,
    docs: list[str] | None = None,
    about: str | None = None,
    confidence: float = 0.5,
) -> dict[str, Any]:
    return {
        "intent": intent.value,
        "slots": slots or {},
        "documents_provided": docs or [],
        "about": about,
        "confidence": confidence,
    }


def _blank(text: str, m: re.Match) -> str:
    return text[: m.start()] + " " * (m.end() - m.start()) + text[m.end() :]


def _line_from_policy(number: str | None) -> str | None:
    if not number:
        return None
    return {"HLT": "health", "MOT": "motor", "TRV": "travel"}.get(number.strip()[:3].upper())


def _enum_from_text(slot: str, text: str, allow_other: bool = False) -> str | None:
    low = text.lower()
    for value, words in ENUM_SYNONYMS[slot].items():
        if value == "other" and not allow_other:
            continue
        if any(re.search(rf"\b{re.escape(w)}\b", low) for w in words):
            return value
    return "other" if allow_other and low.strip() else None
