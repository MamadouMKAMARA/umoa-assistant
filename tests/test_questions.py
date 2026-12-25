"""Tests de la lecture du jeu de test (`src/eval/questions.py`, ticket 04)."""
import unicodedata
from pathlib import Path

import pytest

from src.eval.questions import (
    check_consistency,
    load_questions,
    parse_expected,
    type_gap_of_test_set,
    validate_questions,
)

QUESTIONS = Path(__file__).parent.parent / "eval" / "questions.csv"


# 1. Les articles de la colonne `attendus` sont des entiers
def test_parse_expected_gives_integer_articles():
    result = parse_expected("LBC-01:2 ; LBC-01:29 ; LBC-03:5")
    assert result == {("LBC-01", 2), ("LBC-01", 29), ("LBC-03", 5)}
    assert ("LBC-01", "2") not in result


# 1b. Cellule vide : aucun couple attendu (questions de refus)
def test_parse_expected_empty_cell_gives_empty_set():
    assert parse_expected("") == set()


# 1c. Cellule mal formée : erreur explicite
@pytest.mark.parametrize("cell", ["LBC-01", "LBC-01:deux", "LBC-01:2 ; LBC-01"])
def test_parse_expected_malformed_cell_raises(cell):
    with pytest.raises(ValueError):
        parse_expected(cell)


# 2a. Contrôle de concordance : les articles entre parenthèses ne comptent pas
def test_consistent_row_has_no_problem():
    row = {
        "id": "QX",
        "texte_id": "LBC-01 ; LBC-03",
        "article": "Article 2 (définitions 2 et 51) ; Articles 5 et 6",
        "attendus": "LBC-01:2 ; LBC-03:5 ; LBC-03:6",
    }
    assert check_consistency([row]) == []


# 2b. Un cas fabriqué qui diverge est signalé
def test_divergent_row_is_reported():
    row = {
        "id": "QX",
        "texte_id": "LBC-01",
        "article": "Article 2",
        "attendus": "LBC-01:3 ; LBC-02:2",
    }
    problems = check_consistency([row])
    assert len(problems) >= 1  # l'appariement signale la ligne (un seul problème par ligne)
    assert all("QX" in p for p in problems)


# 2c. Les 30 lignes réelles concordent (textes et articles)
def test_real_questions_attendus_match_texte_id_and_article():
    rows = load_questions(QUESTIONS)
    assert len(rows) == 30
    assert check_consistency(rows) == []


# 3. Q027 exact ; seules Q025 et Q030 sont vides, et ce sont les seules de type refus
def test_real_questions_q027_and_empty_attendus_are_the_refusals():
    rows = {r["id"]: r for r in load_questions(QUESTIONS)}
    assert parse_expected(rows["Q027"]["attendus"]) == {
        ("LBC-01", 2),
        ("LBC-01", 29),
        ("LBC-03", 5),
    }
    empty = {i for i, r in rows.items() if parse_expected(r["attendus"]) == set()}
    refusals = {i for i, r in rows.items() if r["type_question"] == "refus"}
    assert empty == {"Q025", "Q030"}
    assert refusals == empty


# 2d. Appariement texte/article : les règles (a) un seul texte, (b) même nombre, (c) sinon ensembles
def row(texte_id, article, attendus):
    return {"id": "QX", "texte_id": texte_id, "article": article, "attendus": attendus}


def test_pairing_by_position_detects_swapped_articles():
    # Q004 : LBC-02 <-> Article 2, LBC-06 <-> Article 3
    good = row("LBC-02 ; LBC-06", "Article 2 ; Article 3", "LBC-02:2 ; LBC-06:3")
    swapped = row("LBC-02 ; LBC-06", "Article 2 ; Article 3", "LBC-02:3 ; LBC-06:2")
    assert check_consistency([good]) == []
    assert len(check_consistency([swapped])) >= 1


def test_pairing_detects_a_forgotten_pair():
    # Q028 : un seul texte, trois segments
    full = "Article 3 (point c) ; Article 58 ; Article 2 (définitions 2 et 51)"
    assert check_consistency([row("LBC-01", full, "LBC-01:3 ; LBC-01:58 ; LBC-01:2")]) == []
    assert len(check_consistency([row("LBC-01", full, "LBC-01:3 ; LBC-01:58")])) >= 1


def test_pairing_detects_an_extra_pair():
    extra = row("LBC-01", "Article 2", "LBC-01:2 ; LBC-01:3")
    assert len(check_consistency([extra])) >= 1


def test_pairing_by_position_splits_articles_with_and():
    # Q026 : LBC-04 <-> « Articles 5 et 6 »
    ok = row("LBC-01 ; LBC-04", "Article 17 ; Articles 5 et 6", "LBC-01:17 ; LBC-04:5 ; LBC-04:6")
    bad = row("LBC-01 ; LBC-04", "Article 17 ; Articles 5 et 6", "LBC-01:17 ; LBC-04:5")
    assert check_consistency([ok]) == []
    assert len(check_consistency([bad])) >= 1


def test_pairing_falls_back_to_sets_when_counts_differ():
    # Q027 : 2 textes, 3 segments d'article -> comparaison des ensembles seulement
    q027 = row(
        "LBC-01 ; LBC-03",
        "Article 2 (définition 50) ; Article 29 ; Article 5 (point 2)",
        "LBC-01:2 ; LBC-01:29 ; LBC-03:5",
    )
    assert check_consistency([q027]) == []


# Ticket 01, point 1 : colonnes de traçabilité du jeu (D-024, D-026, D-034)
def reglage_rows():
    """Les 30 questions de réglage d'origine (Q001 à Q030), quel que soit le reste du jeu."""
    wanted = {f"Q{n:03d}" for n in range(1, 31)}
    return [r for r in load_questions(QUESTIONS) if r["id"] in wanted]


def test_real_questions_carry_the_new_columns_with_reglage_defaults():
    rows = reglage_rows()
    assert len(rows) == 30
    for row_ in rows:
        assert {"jeu", "niveau", "origine", "relecteur"} <= row_.keys()
        assert row_["jeu"] == "reglage"
        assert row_["origine"] == "main"
        assert row_["niveau"] in {"1", "2", "3", "4"}  # obligatoire depuis le ticket 06


# Ticket 01, point 2 : la validation du jeu, un défaut à la fois (fixtures minuscules)
KNOWN = {("LBC-01", 2), ("LBC-02", 6)}


def valid_row(**changes):
    base = {
        "id": "QA",
        "question": "Quelle est la règle sur les jetons ?",
        "texte_id": "LBC-02",
        "article": "Article 6",
        "attendus": "LBC-02:6",
        "type_question": "simple",
        "jeu": "reglage",
        "niveau": "1",
        "origine": "main",
        "relecteur": "",
    }
    return {**base, **changes}


def assert_one_problem(problems, question_id, field):
    assert len(problems) == 1, problems
    assert question_id in problems[0]
    assert field in problems[0]


def test_valid_row_gives_no_problem():
    assert validate_questions([valid_row(), valid_row(niveau="4", id="QB", question="Autre ?")], KNOWN) == []


# Ticket 06, point 1 : `niveau` est obligatoire, quel que soit le jeu
@pytest.mark.parametrize("set_name", ["reglage", "test", "lot-textes"])
def test_empty_level_is_reported_as_required_with_question_and_field(set_name):
    problems = validate_questions([valid_row(id="QD", jeu=set_name, niveau="")], KNOWN)
    assert_one_problem(problems, "QD", "niveau")
    assert "champ « niveau » : vide, valeur obligatoire (1 à 4)" in problems[0]


def test_expected_article_missing_from_corpus_is_reported_with_question_and_field():
    row_ = valid_row(id="QB", texte_id="LBC-02", article="Article 99", attendus="LBC-02:99")
    assert_one_problem(validate_questions([row_], KNOWN), "QB", "attendus")


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [("type_question", "inconnu"), ("niveau", "5"), ("origine", "humain"), ("jeu", "prod")],
)
def test_value_outside_the_allowed_list_is_reported_with_question_and_field(field, bad_value):
    problems = validate_questions([valid_row(id="QC", **{field: bad_value})], KNOWN)
    assert_one_problem(problems, "QC", field)


def test_identical_questions_in_the_same_set_are_reported_once_as_duplicate():
    rows = [valid_row(id="QA"), valid_row(id="QB")]
    problems = validate_questions(rows, KNOWN)
    assert_one_problem(problems, "QB", "question")
    assert "doublon" in problems[0]
    assert "QA" in problems[0]


def test_near_identical_questions_are_reported_once_as_near_duplicate():
    # 10 mots chacune, 9 en commun dans le même ordre : ROUGE-L = 0,9 > 0,7
    first = "a b c d e f g h i j"
    second = "a b c d e f g h i k"
    problems = validate_questions(
        [valid_row(id="QA", question=first), valid_row(id="QB", question=second)], KNOWN
    )
    assert_one_problem(problems, "QB", "question")
    assert "quasi-doublon" in problems[0]
    assert "QA" in problems[0]


def test_questions_at_exactly_the_threshold_are_not_near_duplicates():
    # 10 mots chacune, 7 en commun dans le même ordre : ROUGE-L = 0,7, pas strictement au-dessus
    first = "a b c d e f g h i j"
    second = "a b c d e f g x y z"
    rows = [valid_row(id="QA", question=first), valid_row(id="QB", question=second)]
    assert validate_questions(rows, KNOWN) == []


def test_same_question_in_two_sets_is_reported_once_as_shared_between_sets():
    rows = [valid_row(id="QA", jeu="reglage"), valid_row(id="QB", jeu="test")]
    problems = validate_questions(rows, KNOWN)
    assert_one_problem(problems, "QB", "jeu")
    assert "QA" in problems[0]
    assert "doublon" not in problems[0]


def test_refusal_question_with_expected_provisions_is_reported():
    row_ = valid_row(id="QR", type_question="refus")  # attendus : LBC-02:6
    assert_one_problem(validate_questions([row_], KNOWN), "QR", "attendus")


def test_non_refusal_question_without_expected_provisions_is_reported():
    row_ = valid_row(id="QN", texte_id="", article="", attendus="")
    assert_one_problem(validate_questions([row_], KNOWN), "QN", "attendus")


def test_refusal_question_without_expected_provisions_is_valid():
    row_ = valid_row(id="QR", type_question="refus", texte_id="", article="", attendus="")
    assert validate_questions([row_], KNOWN) == []


def test_validation_keeps_the_consistency_check_between_attendus_texte_id_and_article():
    row_ = valid_row(id="QK", article="Article 2")  # attendus dit LBC-02:6, article dit 2
    problems = validate_questions([row_], KNOWN)
    assert problems and all("QK" in p for p in problems)


# Ticket 01, point 3 : le vrai jeu de réglage passe la validation (sauté sans dispositions en cache)
def test_real_reglage_set_passes_validation():
    from src.eval.run import ROOT, inventory_ids, load_article_spans

    corpus = ROOT / "corpus" / "processed"
    ids = inventory_ids(ROOT / "corpus" / "inventaire.csv")
    if not all((corpus / text_id / "pages.jsonl").exists() for text_id in ids):
        pytest.skip("corpus/processed absent : lancer l'extraction d'abord")
    known = set(load_article_spans(corpus, ids))
    assert validate_questions(reglage_rows(), known) == []


# Ticket 01, point 5 : écart du jeu de test à la répartition de D-033 (8, 10, 10, 10, 8, 6, 8)
def test_type_gap_counts_only_test_questions_against_the_d033_targets():
    rows = [
        valid_row(id="Q1", jeu="test", type_question="simple"),
        valid_row(id="Q2", jeu="test", type_question="simple"),
        valid_row(id="Q3", jeu="reglage", type_question="synonyme"),  # ignorée : pas du jeu de test
    ]
    gap = type_gap_of_test_set(rows)
    assert gap["simple"] == 2 - 8
    assert gap["synonyme"] == 0 - 10
    assert gap == {
        "simple": -6, "synonyme": -10, "multi-textes": -10, "renvoi": -10,
        "version": -8, "piège": -6, "refus": -8,
    }


# Audit 3 : un `attendus` mal formé est un problème, pas une exception
def test_malformed_attendus_is_reported_instead_of_raising():
    row_ = valid_row(id="QM", attendus="LBC-02:6;LBC-02:7")
    problems = validate_questions([row_], KNOWN)
    assert_one_problem(problems, "QM", "attendus")
    assert "couple mal formé" in problems[0]


# Audit 4 : la même question en NFD et en NFC est la même question
def test_same_question_in_nfd_and_nfc_is_reported_as_shared_between_sets():
    composed = "Quelle est la règle sur les déclarations ?"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    rows = [
        valid_row(id="QA", jeu="reglage", question=composed),
        valid_row(id="QB", jeu="test", question=decomposed),
    ]
    problems = validate_questions(rows, KNOWN)
    assert_one_problem(problems, "QB", "jeu")


# Audit 6 : un quasi-doublon entre deux jeux est une fuite possible, signalée sur `jeu`
def test_near_duplicate_across_two_sets_is_reported_as_possible_leak_on_jeu():
    rows = [
        valid_row(id="QA", jeu="reglage", question="a b c d e f g h i j"),
        valid_row(id="QB", jeu="test", question="a b c d e f g h i k"),
    ]
    problems = validate_questions(rows, KNOWN)
    assert_one_problem(problems, "QB", "jeu")
    assert "fuite possible" in problems[0]
    assert "QA" in problems[0]


# Audit 9 : l'en-tête est vérifié d'abord, une colonne absente n'est pas un KeyError
def test_missing_column_is_reported_once_per_column_instead_of_raising():
    row_ = valid_row()
    del row_["jeu"]
    del row_["origine"]
    problems = validate_questions([row_], KNOWN)
    assert sorted(problems) == ["colonne jeu absente", "colonne origine absente"]
