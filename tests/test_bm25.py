"""Tests de la recherche lexicale BM25 (`src/retrieval/bm25.py`, ticket 07 de la phase 2)."""
import math
from pathlib import Path

import numpy as np
import pytest

from src.eval.questions import load_questions
from src.ingest.cleaning import CLEANING_RULES
from src.retrieval.index import build_corpus_index
from src.retrieval.bm25 import STOPWORDS, BM25Index, K1, B, tokenization_config, tokenize


# Point 1. Tokenisation
def test_tokenize_lowercases_strips_accents_splits_on_non_alphanumerics_and_drops_stopwords():
    tokens = tokenize("L'Établissement de crédit déclare, à la CENTIF, les opérations suspectes.")
    assert tokens == ["etablissement", "credit", "declare", "centif", "operations", "suspectes"]


def test_tokenize_keeps_numbers_and_ordinals():
    assert tokenize("décision n° 021, article 72, 1er alinéa") == [
        "decision", "021", "article", "72", "1er", "alinea",
    ]


def chunk(chunk_id, texte):
    return {"chunk_id": chunk_id, "texte": texte, "texte_id": "LBC-01", "articles": [1]}


# Trois chunks de 2, 3 et 4 termes (avgdl = 3) ; « alpha » est dans deux d'entre eux.
THREE = [
    chunk("d1", "alpha de beta"),
    chunk("d2", "alpha alpha gamma"),
    chunk("d3", "gamma delta delta delta"),
]


# Point 2. Score BM25 égal au calcul à la main ; score 0 : chunk non rendu
def test_bm25_score_matches_the_hand_computation_and_zero_score_chunks_are_not_returned():
    found = BM25Index(THREE).search("alpha", 10)
    # idf(alpha) = ln((3 - 2 + 0,5) / (2 + 0,5) + 1) = ln 1,6
    # (« de » est un mot vide : |d1| = 2 comme sans lui, avgdl = 3)
    # d1 : tf 1, |d| 2 : 1 × 2,5 / (1 + 1,5 × (0,25 + 0,75 × 2/3)) = 2,5 / 2,125
    # d2 : tf 2, |d| 3 : 2 × 2,5 / (2 + 1,5 × (0,25 + 0,75)) = 5 / 3,5
    assert [c["chunk_id"] for c in found] == ["d2", "d1"]  # d3 ne contient pas « alpha »
    assert found[0]["score"] == pytest.approx(math.log(1.6) * 5 / 3.5)
    assert found[1]["score"] == pytest.approx(math.log(1.6) * 2.5 / 2.125)


# Point 3. search(question, k)
def test_search_returns_at_most_k_chunks_best_first_and_keeps_chunk_fields():
    found = BM25Index(THREE).search("alpha", 1)
    assert [c["chunk_id"] for c in found] == ["d2"]
    assert (found[0]["texte_id"], found[0]["articles"], found[0]["texte"]) == (
        "LBC-01", [1], "alpha alpha gamma",
    )  # mêmes champs que la recherche dense : le texte indexé est `chunk["texte"]`


def test_equal_scores_keep_the_order_of_the_chunks():
    twins = [chunk("first", "alpha beta"), chunk("second", "alpha beta"), chunk("other", "gamma")]
    assert [c["chunk_id"] for c in BM25Index(twins).search("alpha", 10)] == ["first", "second"]


def test_a_question_without_any_indexed_term_returns_nothing():
    assert BM25Index(THREE).search("epsilon", 10) == []


# Point 9. La tokenisation est consignée dans la configuration
def test_tokenization_config_records_case_accents_split_and_the_stopword_list_fingerprint():
    config = tokenization_config()
    assert config["lowercase"] is True and config["strip_accents"] is True
    assert config["split"] == "[^a-z0-9]+" and config["stemming"] == "none"
    assert config["stopwords"] == len(STOPWORDS)
    assert (K1, B) == (1.5, 0.75)
    assert len(config["stopwords_sha"]) == 64
    # L'empreinte suit la liste : un mot vide ajouté ne passe pas inaperçu.
    other = tokenization_config(STOPWORDS | {"inventé"})
    assert other["stopwords"] == len(STOPWORDS) + 1
    assert other["stopwords_sha"] != config["stopwords_sha"]
    assert tokenization_config(frozenset(STOPWORDS))["stopwords_sha"] == config["stopwords_sha"]


# Point 10. Corpus réel : la référence exacte de Q005 (eval/questions.csv)
ROOT = Path(__file__).parent.parent


def test_bm25_alone_puts_the_expected_article_of_q005_in_its_top_ten_on_the_cleaned_corpus():
    corpus = ROOT / "corpus" / "processed"
    if not all((corpus / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)):
        pytest.skip("corpus/processed absent")
    index = build_corpus_index(
        corpus, ROOT / "corpus" / "inventaire.csv", lambda texts: np.ones((len(texts), 2)),
        "fake", chunking="dispositions", cleaning=CLEANING_RULES, log=lambda message: None,
    )  # embed factice : seul le découpage nous intéresse
    question = next(q for q in load_questions(ROOT / "eval" / "questions.csv") if q["id"] == "Q005")
    found = BM25Index(index.chunks).search(question["question"], 10)
    assert "LBC-02:art-8" in [c["unit_id"] for c in found]


def test_a_term_repeated_in_the_question_counts_once():
    assert BM25Index(THREE).search("alpha alpha", 10) == BM25Index(THREE).search("alpha", 10)


# Ligatures et apostrophe typographique
def test_ligatures_are_expanded_so_the_spellings_give_the_same_tokens():
    assert tokenize("mise en œuvre") == tokenize("mise en oeuvre") == ["mise", "oeuvre"]
    assert tokenize("manœuvre") == ["manoeuvre"]
    assert tokenize("ŒUVRE Æ") == ["oeuvre", "ae"]


def test_typographic_apostrophe_elides_like_the_straight_one():
    assert tokenize("l’établissement d’un qu’il") == tokenize("l'établissement d'un qu'il")
    assert tokenize("l’établissement") == ["etablissement"]


# N4
def test_search_refuses_k_below_one():
    with pytest.raises(ValueError, match="k"):
        BM25Index(THREE).search("alpha", 0)


def test_an_index_without_any_term_returns_nothing_instead_of_failing():
    assert BM25Index([chunk("x", "de la"), chunk("y", "")]).search("alpha", 10) == []
    assert BM25Index([]).search("alpha", 10) == []
