"""Retriever tests. Most use BM25 or a tiny fake embedder so they run without the ML extras;
the last group uses the real MiniLM model and is skipped when sentence-transformers is absent."""

import hashlib

import numpy as np
import pytest

from claimcheck.config import DEFAULT_DATA_DIR
from claimcheck.domain import retriever as rmod
from claimcheck.domain.retriever import RRF_K, Retriever, load_clauses, tokenize

WORDING = DEFAULT_DATA_DIR / "policy_wording"


class HashEmbedder:
    """Deterministic bag-of-words vectors: enough to exercise the dense and fusion code paths."""

    dim = 256

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                out[row, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture(scope="module")
def clauses():
    return load_clauses(WORDING)


@pytest.fixture(scope="module")
def bm25(clauses):
    return Retriever(clauses, mode="bm25")


@pytest.fixture(scope="module")
def fake_hybrid(clauses):
    return Retriever(clauses, mode="hybrid", embedder=HashEmbedder())


# --- Corpus parsing -------------------------------------------------------------------------


def test_clauses_are_parsed_with_line_section_and_title(clauses):
    assert len(clauses) == 38
    by_id = {c.id: c for c in clauses}
    c = by_id["MOT-2.1"]
    assert (c.line, c.title) == ("motor", "Third-party-only cover")
    assert c.section == "Section 2: Types of cover"
    assert "does not include loss of or damage to the insured vehicle" in c.text
    assert "###" not in c.text and "\n" not in c.text
    assert {cl.line for cl in clauses} == {"health", "motor", "travel"}


def test_sentence_split_keeps_rupee_amounts_together(clauses):
    hlt53 = next(c for c in clauses if c.id == "HLT-5.3")
    assert len(hlt53.sentences()) == 1 and "₹1,00,000" in hlt53.sentences()[0]


def test_tokenize_drops_stopwords_keeps_negation_and_stems():
    assert tokenize("Why do they even need my passport?") == ["need", "passport"]
    assert tokenize("receipts") == tokenize("receipt")
    assert "not" in tokenize("theft is not covered")


# --- BM25 -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query,line,expected",
    [
        ("What is a PIR?", "travel", "TRV-6.2"),
        ("why do I need KYC", "health", "HLT-5.3"),
        ("theft FIR keys", "motor", "MOT-5.3"),
        ("dental treatment", "health", "HLT-3.2"),
        ("insured declared value IDV", "motor", "MOT-1.1"),
    ],
)
def test_bm25_finds_exact_terms(bm25, query, line, expected):
    assert bm25.search(query, line=line, k=1)[0].clause.id == expected


def test_line_filter_restricts_results(bm25):
    hits = bm25.search("documents needed for a claim", line="travel", k=5)
    assert len(hits) == 5 and all(h.clause.line == "travel" for h in hits)
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]


def test_get_and_edge_cases(bm25):
    assert bm25.get("TRV-6.1").title == "Proof of identity and travel"
    assert bm25.get("XYZ-1.1") is None
    assert bm25.search("   ") == []
    assert bm25.search("passport", line="pets") == []
    with pytest.raises(ValueError):
        bm25.search("passport", mode="faiss")


# --- Fusion and degradation -----------------------------------------------------------------


def test_reciprocal_rank_fusion_math():
    a = [(0, 9.0), (1, 5.0), (2, 1.0)]
    b = [(2, 0.9), (0, 0.8), (1, 0.1)]
    fused = dict(Retriever._fuse([a, b]))
    assert fused[0] == pytest.approx(1 / (RRF_K + 1) + 1 / (RRF_K + 2))
    assert fused[2] == pytest.approx(1 / (RRF_K + 3) + 1 / (RRF_K + 1))
    assert [i for i, _ in Retriever._fuse([a, b])] == [0, 2, 1]


@pytest.mark.parametrize("mode", ["bm25", "embedding", "hybrid"])
def test_every_mode_returns_k_ranked_hits(fake_hybrid, mode):
    hits = fake_hybrid.search("baggage lost by the airline", line="travel", k=3, mode=mode)
    assert len(hits) == 3 and [h.rank for h in hits] == [1, 2, 3]
    assert all(h.score > 0 for h in hits)


def test_falls_back_to_bm25_when_embeddings_cannot_load(clauses, monkeypatch, caplog):
    def broken(*_args, **_kwargs):
        raise ImportError("No module named 'sentence_transformers'")

    monkeypatch.setattr(rmod, "SentenceTransformerEmbedder", broken)
    r = Retriever(clauses, mode="hybrid")
    assert r.degraded and r.mode == "bm25"
    assert "falls back to BM25" in caplog.text
    # Asking for embeddings explicitly still answers, from BM25.
    assert r.search("PIR", line="travel", k=1, mode="embedding")[0].clause.id == "TRV-6.2"


def test_best_sentence_without_embeddings_uses_word_overlap(bm25):
    quote = bm25.best_sentence(bm25.get("MOT-2.1"), "theft of my insured vehicle not covered")
    assert quote.startswith("Third-party-only cover does not include loss of or damage")


# --- Real embeddings (needs requirements-ml.txt) --------------------------------------------


@pytest.fixture(scope="module")
def real_hybrid(clauses):
    pytest.importorskip("sentence_transformers")
    return Retriever(clauses, mode="hybrid")


@pytest.mark.parametrize(
    "query,line,expected",
    [
        ("my bike was stolen, the cops have it on record", "motor", "MOT-5.3"),
        ("Why do they even need my passport?", "travel", "TRV-6.1"),
        ("I got sick 10 days after buying the policy", "health", "HLT-3.1"),
        ("can I cancel my holiday because I changed my mind", "travel", "TRV-2.3"),
        ("non-traceable certificate", "motor", "MOT-5.3"),
    ],
)
def test_hybrid_handles_paraphrases_and_exact_terms(real_hybrid, query, line, expected):
    assert expected in [h.clause.id for h in real_hybrid.search(query, line=line, k=3)]


def test_hybrid_quotes_the_passport_sentence(real_hybrid):
    quote = real_hybrid.best_sentence(real_hybrid.get("TRV-6.1"), "Why do they even need my passport?")
    assert quote.startswith("Claims must include proof of identity and travel dates")
