"""Tests du générateur de questions (ticket 10 de la phase 3) : LLM factice, aucun texte réglementaire."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from src.eval.generator import generate_candidates, load_unit, read_candidates, write_candidates
from src.eval.questions import check_consistency, load_questions, parse_expected

QUESTIONS_CSV = Path(__file__).resolve().parent.parent / "eval" / "questions.csv"

UNIT = {
    "unit_id": "LBC-01:art-3", "texte_id": "LBC-01", "article": 3, "citable": True,
    "texte": "Texte factice de la disposition.",
}  # fmt: skip
MODELS = {"generator_model": "gen:7b", "judge_model": "judge:32b", "answer_model": "answer:3b"}


class FakeLLM:
    """LLM factice : rend les réponses dans l'ordre et compte les appels."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def generation(*questions):
    return json.dumps({"questions": list(questions)})


def evolution(question, constraint="une contrainte factice"):
    return json.dumps({"question": question, "contrainte": constraint})


def generate(llm, requested_type="synonyme", existing=(), unit=UNIT, **kw):
    return generate_candidates(unit, requested_type, llm, existing_questions=list(existing), **MODELS, **kw)


def test_candidates_carry_the_source_provision_as_expected_and_the_requested_type():
    llm = FakeLLM(generation("Première question factice ?"), evolution("Première question factice, évoluée ?"))
    rows, _ = generate(llm)
    assert len(rows) == 1
    row = rows[0]
    assert row["type_question"] == "synonyme"
    assert row["texte_id"] == "LBC-01" and row["article"] == "Article 3"
    assert parse_expected(row["attendus"]) == {("LBC-01", 3)}
    assert check_consistency([row]) == []


def test_near_duplicates_of_the_existing_set_or_of_another_candidate_are_discarded_and_counted():
    existing = [{"question": "Quelle est la règle factice numéro un pour le client ?"}]
    llm = FakeLLM(
        generation(
            "Quelle est la règle factice numéro un pour le client ?",  # identique au jeu
            "Comment s'applique le mécanisme inventé de la seconde sorte ?",
            "Comment s'applique le mécanisme inventé de la seconde sorte donc ?",  # proche de la précédente
            "Que prévoit le dispositif imaginaire d'un tout autre genre ?",
        ),
        *[evolution(q) for q in (  # l'évolution rend ici chaque question telle quelle
            "Quelle est la règle factice numéro un pour le client ?",
            "Comment s'applique le mécanisme inventé de la seconde sorte ?",
            "Comment s'applique le mécanisme inventé de la seconde sorte donc ?",
            "Que prévoit le dispositif imaginaire d'un tout autre genre ?",
        )],
    )
    rows, report = generate(llm, existing=existing)
    assert [r["question"] for r in rows] == [
        "Comment s'applique le mécanisme inventé de la seconde sorte ?",
        "Que prévoit le dispositif imaginaire d'un tout autre genre ?",
    ]
    assert report["duplicate_existing"] == 1
    assert report["duplicate_candidate"] == 1


def test_refusal_type_is_rejected_before_any_llm_call():
    llm = FakeLLM()
    with pytest.raises(ValueError, match="refus"):
        generate(llm, requested_type="refus")
    assert llm.prompts == []


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one_candidate_row():
    llm = FakeLLM(generation("Une question factice ?"), evolution("Une question factice évoluée ?"))
    return generate(llm)[0]


def test_candidates_are_written_to_a_review_file_and_the_question_set_is_untouched(tmp_path):
    questions = tmp_path / "questions.csv"
    shutil.copy(QUESTIONS_CSV, questions)
    before = sha256(questions)
    out = tmp_path / "a-relire.csv"
    write_candidates(one_candidate_row(), out, questions)
    with open(out, encoding="utf-8", newline="") as f:
        written = list(csv.DictReader(f))
    assert list(written[0]) == [*load_questions(questions)[0], "modele_generateur", "disposition_source", "evolution"]
    assert written[0]["origine"] == "llm-relu" and written[0]["relecteur"] == ""
    assert written[0]["jeu"] in ("", "test")
    assert written[0]["modele_generateur"] == "gen:7b" and written[0]["disposition_source"] == "LBC-01:art-3"
    assert sha256(questions) == before


def test_writing_to_the_question_set_file_is_refused_even_through_another_path(tmp_path):
    questions = tmp_path / "questions.csv"
    shutil.copy(QUESTIONS_CSV, questions)
    before = sha256(questions)
    detour = tmp_path / "." / "questions.csv"  # même fichier, autre écriture du chemin
    with pytest.raises(ValueError, match="jeu de questions"):
        write_candidates(one_candidate_row(), detour, questions)
    assert sha256(questions) == before


@pytest.mark.parametrize(
    "models",
    [
        {"judge_model": "gen:7b"},
        {"answer_model": "gen:7b"},
        {"generator_model": "gen", "answer_model": "gen:latest"},  # même modèle Ollama
    ],
    ids=["same-as-judge", "same-as-answer", "latest-tag-is-the-same-model"],
)
def test_generator_model_equal_to_judge_or_answer_model_is_refused_before_any_call(models):
    llm = FakeLLM()
    with pytest.raises(ValueError, match="D-034"):
        generate_candidates(UNIT, "synonyme", llm, existing_questions=[], **{**MODELS, **models})
    assert llm.prompts == []


def test_each_candidate_is_evolved_by_a_second_call_and_the_evolution_is_traced():
    llm = FakeLLM(
        generation("Question d'origine factice ?"),
        evolution("Question évoluée factice avec une condition de plus ?", "ajouter une condition"),
    )
    rows, _ = generate(llm)
    assert len(llm.prompts) == 2
    assert "Question d'origine factice ?" in llm.prompts[1]  # l'évolution part de la candidate
    assert rows[0]["question"] == "Question évoluée factice avec une condition de plus ?"
    assert "Question d'origine factice ?" in rows[0]["evolution"]
    assert "ajouter une condition" in rows[0]["evolution"]


def test_writing_to_the_question_set_is_refused_with_another_case_a_dotdot_path_or_a_symlink(tmp_path):
    questions = tmp_path / "questions.csv"
    shutil.copy(QUESTIONS_CSV, questions)
    (tmp_path / "sub").mkdir()
    (tmp_path / "lien.csv").symlink_to(questions)
    variants = [tmp_path / "sub" / ".." / "questions.csv", tmp_path / "lien.csv"]
    if (tmp_path / "QUESTIONS.CSV").exists():  # système de fichiers insensible à la casse (APFS)
        variants.append(tmp_path / "QUESTIONS.CSV")
    before = sha256(questions)
    for variant in variants:
        with pytest.raises(ValueError, match="jeu de questions"):
            write_candidates(one_candidate_row(), variant, questions)
    assert sha256(questions) == before
    assert len(variants) >= 2


def test_llm_replies_wrapped_in_json_code_fences_are_read():
    fence = "```json\n{}\n```"
    llm = FakeLLM(
        fence.format(generation("Question factice sous balises ?")),
        fence.format(evolution("Question factice sous balises, évoluée ?")),
    )
    rows, report = generate(llm)
    assert [r["question"] for r in rows] == ["Question factice sous balises, évoluée ?"]
    assert report["invalid_generation"] == report["invalid_evolution"] == 0


def test_non_string_fields_are_counted_as_invalid_and_never_crash_or_leak_a_repr():
    llm = FakeLLM(
        generation(
            {"question": "objet au lieu d'une chaîne"}, "Première question factice ?",
            ["liste"], "Seconde question factice, autre ?",
        ),
        evolution(["x"]),  # question non chaîne
        json.dumps({"question": "Question évoluée valide ?", "contrainte": ["pas une chaîne"]}),
    )
    rows, report = generate(llm)
    assert rows == []
    assert report["invalid_generation"] == 2  # les deux entrées non chaînes, ignorées avant évolution
    assert report["invalid_evolution"] == 2
    assert len(llm.prompts) == 3  # génération + une évolution par entrée chaîne


@pytest.mark.parametrize("requested_type", ["multi-textes", "renvoi", "version"])
def test_types_needing_several_provisions_are_refused_before_any_call(requested_type):
    llm = FakeLLM()
    with pytest.raises(ValueError, match="plusieurs dispositions"):
        generate(llm, requested_type=requested_type)
    assert llm.prompts == []


def test_an_existing_review_file_is_appended_to_with_continuing_ids_and_never_overwritten(tmp_path):
    questions = tmp_path / "questions.csv"
    shutil.copy(QUESTIONS_CSV, questions)
    out = tmp_path / "a-relire.csv"
    write_candidates(one_candidate_row(), out, questions)
    first_lines = out.read_text(encoding="utf-8").splitlines()

    # Deuxième séance : la candidate déjà relue compte comme une question existante.
    present = read_candidates(out)
    llm = FakeLLM(
        generation("Une question factice ?", "Autre sujet factice, tout à fait différent ?"),
        evolution("Une question factice évoluée ?"),
        evolution("Autre sujet factice évolué, tout à fait différent ?"),
    )
    rows, report = generate(llm, existing=present)
    assert report["duplicate_existing"] == 1  # dédupliquée contre le fichier à relire
    write_candidates(rows, out, questions)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[: len(first_lines)] == first_lines  # rien d'écrasé, un seul en-tête
    assert [r["id"] for r in read_candidates(out)] == ["CAND001", "CAND002"]


def test_a_review_file_holding_only_the_header_does_not_get_a_second_header(tmp_path):
    questions = tmp_path / "questions.csv"
    shutil.copy(QUESTIONS_CSV, questions)
    out = tmp_path / "a-relire.csv"
    write_candidates([], out, questions)  # séance sans candidate retenue
    write_candidates(one_candidate_row(), out, questions)
    assert len(read_candidates(out)) == 1
    assert sum(line.startswith("id,") for line in out.read_text(encoding="utf-8").splitlines()) == 1


def write_index(directory, chunks):
    directory.mkdir()
    (directory / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks), encoding="utf-8")


def test_unit_loading_explains_a_missing_index_an_annex_without_article_and_an_unknown_unit(tmp_path):
    with pytest.raises(SystemExit, match="index"):
        load_unit("LBC-01:art-3", tmp_path / "absent")
    index = tmp_path / "index"
    write_index(index, [
        {"unit_id": "LBC-01:annexe-1", "texte_id": "LBC-01", "articles": [], "citable": True, "texte": "x"},
        {"unit_id": "LBC-01:art-3", "texte_id": "LBC-01", "articles": [3], "citable": True, "texte": "Texte."},
    ])
    with pytest.raises(SystemExit, match="sans article"):
        load_unit("LBC-01:annexe-1", index)
    with pytest.raises(SystemExit, match="introuvable"):
        load_unit("LBC-01:art-99", index)
    assert load_unit("LBC-01:art-3", index)["article"] == 3
