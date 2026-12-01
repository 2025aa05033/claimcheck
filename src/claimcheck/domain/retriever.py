"""Hybrid retrieval over the synthetic policy wording (data/policy_wording/*.md).

Two retrievers rank the clauses independently and reciprocal rank fusion (RRF) merges them:

* BM25 (rank-bm25) catches exact terms such as "FIR", "PIR" or "KYC".
* Dense embeddings (sentence-transformers, all-MiniLM-L6-v2, cosine similarity) catch
  paraphrases such as "cops" for police or "airline lost my bag" for baggage loss.

RRF uses only ranks, not raw scores, so the two very different score scales never need
calibrating: score(c) = sum over retrievers of 1 / (RRF_K + rank(c)).

If sentence-transformers is not installed (or the model can't load), the retriever degrades
to BM25 only and says so through `degraded`. The rest of the system works either way.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

log = logging.getLogger(__name__)

MODES = ("hybrid", "bm25", "embedding")
RRF_K = 60  # the constant from Cormack et al. (2009); dampens the weight of top ranks

_SECTION = re.compile(r"^## (.+)$")
_CLAUSE = re.compile(r"^### ([A-Z]{3}-\d+\.\d+) (.+)$")
_TOKEN = re.compile(r"[a-z0-9₹]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z₹(])")

# Small English stopword list: enough to stop BM25 rewarding "the", "my", "do".
STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each even few for from
    further had has have having he her here hers him his how i if in into is it its itself just
    me more most my myself no nor not now of off on once only or other our ours out over own
    same she should so some such than that the their theirs them then there these they this
    those through to too under until up very was we were what when where which while who whom
    why will with would you your yours yourself""".split()  # noqa: SIM905 (readable as prose)
)
# Words that carry meaning in insurance questions even though they are often stopwords.
KEEP = frozenset({"not", "no", "only", "before", "after", "under", "over", "until"})
LINE_NAMES = {"HLT": "health", "MOT": "motor", "TRV": "travel"}


@dataclass(frozen=True)
class Clause:
    id: str
    line: str  # health | motor | travel
    section: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.text}"

    def sentences(self) -> list[str]:
        return [s.strip() for s in _SENTENCE.split(self.text) if s.strip()]


@dataclass(frozen=True)
class Hit:
    clause: Clause
    score: float  # RRF score in hybrid mode, raw BM25 or cosine score otherwise
    rank: int


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:  # (n, dim), rows L2-normalised
        ...


class SentenceTransformerEmbedder:
    """Loads the model lazily on first use (a few seconds on CPU, ~90 MB download once)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vectors, dtype=np.float32)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens, stopwords removed, with a light plural/suffix stemmer so that
    'receipts' matches 'receipt' and 'stamps' matches 'stamp'."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS and tok not in KEEP:
            continue
        out.append(_stem(tok))
    return out


def _stem(tok: str) -> str:
    if len(tok) <= 3 or tok.isdigit():
        return tok
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3 and not tok.endswith("ss"):
            return tok[: len(tok) - len(suffix)] + repl
    return tok


def load_clauses(wording_dir: Path) -> list[Clause]:
    """Parse '### <ID> <Title>' headings and their body text from every wording file."""
    clauses: list[Clause] = []
    for path in sorted(wording_dir.glob("*.md")):
        clauses += _parse_wording(path.read_text(encoding="utf-8"))
    if not clauses:
        raise ValueError(f"no clauses found in {wording_dir}")
    return clauses


def _parse_wording(markdown: str) -> list[Clause]:
    clauses: list[Clause] = []
    section = ""
    current: tuple[str, str] | None = None  # (clause id, title) being read
    body: list[str] = []
    for line in [*markdown.splitlines(), "## <end>"]:  # sentinel heading flushes the last clause
        clause_m, section_m = _CLAUSE.match(line), _SECTION.match(line)
        if (clause_m or section_m) and current:
            cid, title = current
            clauses.append(Clause(cid, LINE_NAMES[cid[:3]], section, title, " ".join(" ".join(body).split())))
            current = None
        if clause_m:
            current, body = (clause_m.group(1), clause_m.group(2).strip()), []
        elif section_m:
            section = section_m.group(1).strip()
        elif current:
            body.append(line)
    return clauses


class Retriever:
    def __init__(
        self,
        clauses: list[Clause],
        mode: str = "hybrid",
        embedder: Embedder | None = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.clauses = clauses
        self._by_id = {c.id: c for c in clauses}
        # The title is repeated so that a match on the heading counts a little more.
        self._bm25 = BM25Okapi([tokenize(f"{c.title} {c.title} {c.text}") for c in clauses])
        self.embedder = embedder
        self.degraded = False
        if self.embedder is None and mode != "bm25":
            try:
                self.embedder = SentenceTransformerEmbedder(embedding_model)
            except Exception as exc:  # ImportError, or a download/load failure
                log.warning("embeddings unavailable (%s); retrieval falls back to BM25 only", exc)
                self.degraded = True
        self.mode = "bm25" if self.embedder is None else mode
        self._vectors = self.embedder.encode([c.full_text for c in clauses]) if self.embedder else None

    @classmethod
    def from_dir(cls, data_dir: Path, mode: str = "hybrid", **kwargs) -> Retriever:
        return cls(load_clauses(data_dir / "policy_wording"), mode=mode, **kwargs)

    # Public interface ------------------------------------------------------------------------

    def get(self, clause_id: str) -> Clause | None:
        return self._by_id.get(clause_id)

    def search(self, query: str, line: str | None = None, k: int = 3, mode: str | None = None) -> list[Hit]:
        """Top-k clauses for the query, optionally restricted to one policy line.

        `mode` overrides the retriever's default for one call (the evaluation compares all three).
        """
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "bm25" and self._vectors is None:
            mode = "bm25"
        candidates = [i for i, c in enumerate(self.clauses) if line is None or c.line == line]
        if not candidates or not query.strip():
            return []

        if mode == "bm25":
            ranked = self._rank_bm25(query, candidates)
        elif mode == "embedding":
            ranked = self._rank_dense(query, candidates)
        else:
            ranked = self._fuse([self._rank_bm25(query, candidates), self._rank_dense(query, candidates)])
        return [Hit(self.clauses[i], score, rank) for rank, (i, score) in enumerate(ranked[:k], start=1)]

    def best_sentence(self, clause: Clause, query: str) -> str:
        """The single sentence of a clause that best answers the query, for quoting to the user."""
        sentences = clause.sentences()
        if len(sentences) <= 1:
            return clause.text
        if self.embedder is not None:
            q = self.embedder.encode([query])[0]
            scores = self.embedder.encode(sentences) @ q
            return sentences[int(np.argmax(scores))]
        q_tokens = set(tokenize(query))
        overlaps = [len(q_tokens & set(tokenize(s))) for s in sentences]
        return sentences[int(np.argmax(overlaps))]  # ties go to the earlier sentence

    # Ranking ---------------------------------------------------------------------------------

    def _rank_bm25(self, query: str, candidates: list[int]) -> list[tuple[int, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        return sorted(((i, float(scores[i])) for i in candidates), key=lambda x: (-x[1], x[0]))

    def _rank_dense(self, query: str, candidates: list[int]) -> list[tuple[int, float]]:
        q = self.embedder.encode([query])[0]
        scores = self._vectors @ q
        return sorted(((i, float(scores[i])) for i in candidates), key=lambda x: (-x[1], x[0]))

    @staticmethod
    def _fuse(rankings: list[list[tuple[int, float]]]) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, (i, _score) in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
