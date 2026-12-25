"""Tests du vocabulaire ajouté à la question (`src/retrieval/vocabulary.py`)."""
import csv
import json

import pytest

from src.ingest.cleaning import CLEANING_RULES, clean_pages
from src.ingest.dispositions import structure_text
from src.retrieval.vocabulary import COLUMNS, ROOT, VOCABULARY_PATH, load_vocabulary, normalize

EPNFD = "Entreprises et Professions Non Financières Désignées"
PPE = "Personnes Politiquement Exposées"


def table(tmp_path, *rows):
    path = tmp_path / "v.csv"
    path.write_text("\n".join([",".join(COLUMNS), *rows]) + "\n", encoding="utf-8")
    return path


def test_normalize_drops_case_accents_punctuation_and_plurals():
    assert normalize("Les œuvres d'Art, AGENTS immobiliers") == "le oeuvre d art agent immobilier"


@pytest.mark.parametrize(("question", "terms"), [
    ("Un notaire doit-il déclarer ?", [EPNFD]),
    ("Les notaires et les avocats sont-ils concernés ?", [EPNFD]),  # un terme, une seule fois
    ("Une fondation dirigée par un député", ["Organisme à but non lucratif", PPE]),
    ("Que décide le Conseil des Ministres ?", []),
    ("Le conseil des ministres peut-il viser un ministre ?", [PPE]),
    ("Que doit faire une banque ?", []),
    ("Les personnes politiquement exposées, ou PPE", []),  # le terme est déjà là
    ("Le notariat", []),  # mots entiers seulement
])
def test_terms_of_the_real_table(question, terms):
    assert load_vocabulary().terms(question) == terms


def test_expand_adds_the_terms_after_the_question_or_leaves_it_unchanged():
    vocabulary = load_vocabulary()
    assert vocabulary.expand("Un notaire ?") == f"Un notaire ? ({EPNFD})"
    assert vocabulary.expand("Une banque ?") == "Une banque ?"


def test_only_the_wrapped_search_receives_the_expanded_question():
    seen = []
    search = load_vocabulary().wrap(lambda question, k: seen.append((question, k)) or ["c"])
    assert search("Un notaire ?", 5) == ["c"]
    assert seen == [(f"Un notaire ? ({EPNFD})", 5)]


@pytest.mark.parametrize(("rows", "message"), [
    (["a,T,S,p,loi,", "A,T,S,p,loi,"], "double"),
    (["a,T,,p,loi,"], "manquant"),
    (["a,T,S,p,autre,"], "nature"),
])
def test_a_faulty_table_is_refused(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        load_vocabulary(table(tmp_path, *rows))


def test_every_term_and_every_proof_is_written_in_the_cited_disposition():
    """Règle 1 : aucun terme inventé. Chaque terme et chaque preuve se lisent dans la source citée."""
    with (ROOT / "corpus" / "inventaire.csv").open(encoding="utf-8", newline="") as handle:
        inventory = {row["id"]: row for row in csv.DictReader(handle)}
    texts = {}
    entries = load_vocabulary().entries
    for text_id in {entry.source.split(":")[0] for entry in entries}:
        path = ROOT / "corpus" / "processed" / text_id / "pages.jsonl"
        if not path.exists():
            pytest.skip(f"cache absent (non versionné) : {path}")
        pages = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        result = structure_text(clean_pages(pages, CLEANING_RULES), inventory[text_id])
        texts |= {d["unit_id"]: f" {normalize(d['texte'])} " for d in result.dispositions}
    missing = [(e.word, wanted) for e in entries for wanted in (e.term, e.proof)
               if f" {normalize(wanted)} " not in texts[e.source]]
    assert missing == []


def test_usage_rows_are_marked_and_the_file_is_versioned_as_written():
    with VOCABULARY_PATH.open(encoding="utf-8", newline="") as handle:
        usage = {row["mot_courant"] for row in csv.DictReader(handle) if row["nature"] == "usage"}
    assert {"cryptomonnaie", "bureau de change"} <= usage  # mots absents des définitions
