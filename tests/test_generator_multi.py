"""Tests du générateur à plusieurs dispositions (ticket 22) : LLM factice, aucun texte réglementaire."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

from src.eval.generator import (
    TYPE_RULES, generate_candidates, generate_multi_candidates, main, read_candidates,
)  # fmt: skip
from src.eval.questions import validate_questions

QUESTIONS_CSV = Path(__file__).resolve().parent.parent / "eval" / "questions.csv"

MODELS = {"generator_model": "gen:7b", "judge_model": "judge:32b", "answer_model": "answer:3b"}
STATUS = {"T-A": "en vigueur", "T-B": "en vigueur", "T-OLD": "abrogé"}


def unit(texte_id, article, texte=None):
    return {
        "unit_id": f"{texte_id}:art-{article}", "texte_id": texte_id, "article": article, "citable": True,
        "texte": texte or f"Contenu factice de la disposition {article} du texte {texte_id}.",
    }  # fmt: skip


FIRST, SECOND = unit("T-A", 3), unit("T-B", 5)


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def generate(llm, units=(FIRST, SECOND), requested_type="multi-textes", existing=(), **kw):
    return generate_multi_candidates(
        list(units), requested_type, llm, existing_questions=list(existing),
        status_of=STATUS.__getitem__, **{**MODELS, **kw},
    )  # fmt: skip


def assert_refused_without_call(match, **kw):
    llm = FakeLLM()
    with pytest.raises(ValueError, match=match):
        generate(llm, **kw)
    assert llm.prompts == []


@pytest.mark.parametrize("units", [[FIRST], [FIRST, FIRST]], ids=["only-one", "same-one-twice"])
def test_at_least_two_different_provisions_are_required(units):
    assert_refused_without_call("au moins 2 dispositions", units=units)


def test_multi_text_questions_need_two_different_texts():
    assert_refused_without_call("2 textes différents", units=[FIRST, unit("T-A", 4)])


@pytest.mark.parametrize(
    "units",
    [[FIRST, SECOND], [unit("T-OLD", 1), unit("T-OLD", 2)]],
    ids=["no-repealed-text", "no-text-in-force"],
)
def test_version_questions_need_a_repealed_text_and_a_text_in_force(units):
    assert_refused_without_call("abrogé", units=units, requested_type="version")


def test_cross_reference_questions_need_the_first_provision_to_cite_every_other_one():
    first = unit("T-A", 3, "Contenu factice qui renvoie à l'article 4 du même texte.")
    assert_refused_without_call("T-A:art-9", units=[first, unit("T-A", 4), unit("T-A", 9)], requested_type="renvoi")


@pytest.mark.parametrize(
    ("kw", "match"),
    [({"judge_model": "gen:7b"}, "D-034"), ({"answer_model": "gen:7b"}, "D-034"),
     ({"requested_type": "simple"}, "types admis")],
    ids=["same-as-judge", "same-as-answer", "single-provision-type"],
)
def test_same_models_and_types_are_enforced_as_for_a_single_provision(kw, match):
    assert_refused_without_call(match, **kw)


def quote(provision):
    return provision["texte"][:40]


def item(question="Question factice qui croise deux dispositions ?", units=(FIRST, SECOND), **changes):
    base = {"question": question, "reponse": "Réponse factice proposée.",
            "extraits": {u["unit_id"]: quote(u) for u in units}}  # fmt: skip
    return {**base, **changes}


def reply(*items):
    return json.dumps({"questions": list(items)})


def review(row):
    return {**row, "id": "Q900", "difficulte": "moyenne", "niveau": "2", "jeu": "reglage", "relecteur": "relecteur"}


def test_a_candidate_lists_every_provision_and_passes_validation_once_reviewed():
    llm = FakeLLM(reply(item()))
    rows, _ = generate(llm)
    assert len(llm.prompts) == 1  # une seule étape, sans évolution
    assert FIRST["texte"] in llm.prompts[0] and SECOND["texte"] in llm.prompts[0]
    (row,) = rows
    assert row["attendus"] == "T-A:3 ; T-B:5"
    assert row["texte_id"] == "T-A ; T-B" and row["article"] == "Article 3 ; Article 5"
    assert row["type_question"] == "multi-textes" and row["origine"] == "llm-relu"
    assert row["reponse_attendue"] == "Réponse factice proposée."
    assert row["notes"].startswith("à relire")
    assert row["modele_generateur"] == "gen:7b"
    assert row["disposition_source"] == "T-A:art-3 ; T-B:art-5"
    assert row["evolution"].startswith("extraits : ") and quote(SECOND) in row["evolution"]
    assert validate_questions([review(row)], {("T-A", 3), ("T-B", 5)}) == []


@pytest.mark.parametrize(
    "bad_extract",
    ["Citation inventée absente de la disposition.", SECOND["texte"][:19], "", "   ", None, ["liste"]],
    ids=["invented", "too-short", "empty", "blank", "missing", "not-a-string"],
)
def test_a_question_whose_extract_is_not_found_in_its_provision_is_rejected_and_counted(bad_extract):
    extracts = {FIRST["unit_id"]: quote(FIRST)}
    if bad_extract is not None:
        extracts[SECOND["unit_id"]] = bad_extract
    rows, report = generate(FakeLLM(reply(item(extraits=extracts))))
    assert rows == []
    assert report["unsupported"] == 1


def test_extracts_are_matched_with_normalised_blanks_and_apostrophes():
    first = unit("T-A", 3, "Contenu factice de l’organe\nde   contrôle imaginaire.")
    extracts = {first["unit_id"]: "de l'organe de contrôle", SECOND["unit_id"]: quote(SECOND)}
    rows, report = generate(FakeLLM(reply(item(extraits=extracts))), units=[first, SECOND])
    assert len(rows) == 1 and report["unsupported"] == 0


@pytest.mark.parametrize(
    "question",
    ["Que dit l'article 4 sur ce point ?", "Article 4 : quelle règle ?", "Que prévoit l'art. 4 ?",
     "Que prévoient les articles 3 et 4 ?"],
)
def test_a_cross_reference_question_naming_the_target_article_is_rejected_and_counted(question):
    first = unit("T-A", 3, "Contenu factice qui renvoie à l'article 4 du même texte.")
    target = unit("T-A", 4)
    units = [first, target]
    llm = FakeLLM(reply(
        item(question, units=units),
        item("Selon l'article 3, quelle obligation factice s'ajoute ?", units=units),  # la source est permise
    ))  # fmt: skip
    rows, report = generate(llm, units=units, requested_type="renvoi")
    assert [r["question"] for r in rows] == ["Selon l'article 3, quelle obligation factice s'ajoute ?"]
    assert report["names_target"] == 1


@pytest.mark.parametrize("output", ["pas du JSON", "[]", '{"questions": "une chaîne"}', None])
def test_an_unreadable_reply_is_counted_and_never_repaired(output):
    rows, report = generate(FakeLLM(output))
    assert rows == [] and report["invalid_generation"] == 1


def test_malformed_entries_are_counted_and_the_valid_one_is_kept():
    llm = FakeLLM(reply("chaîne nue", item(question=["x"]), item(reponse=""), item()))
    rows, report = generate(llm)
    assert len(rows) == 1 and report["invalid_generation"] == 3


def test_near_duplicates_of_the_existing_set_or_of_another_candidate_are_discarded_and_counted():
    existing = [{"question": "Quelle est la règle factice numéro un pour le client ?"}]
    llm = FakeLLM(reply(
        item("Quelle est la règle factice numéro un pour le client ?"),
        item("Comment s'applique le mécanisme inventé de la seconde sorte ?"),
        item("Comment s'applique le mécanisme inventé de la seconde sorte donc ?"),
    ))  # fmt: skip
    rows, report = generate(llm, existing=existing)
    assert [r["question"] for r in rows] == ["Comment s'applique le mécanisme inventé de la seconde sorte ?"]
    assert report["duplicate_existing"] == 1 and report["duplicate_candidate"] == 1


def test_command_line_checks_a_reply_file_without_ollama_and_leaves_the_question_set_untouched(
    tmp_path, monkeypatch,
):  # fmt: skip
    # Identifiants du registre (statuts lus dans corpus/inventaire.csv), contenus factices.
    units = [unit("LBC-03", 3), unit("LBC-05", 4)]
    (tmp_path / "chunks.jsonl").write_text(
        "\n".join(json.dumps({**u, "articles": [u["article"]]}) for u in units), encoding="utf-8"
    )
    monkeypatch.setattr("src.generation.answer.REFERENCE_INDEX_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "ollama", None)  # tout `import ollama` échouerait
    reply_file, out = tmp_path / "reponse.json", tmp_path / "a-relire.csv"
    reply_file.write_text(reply(item(units=units)), encoding="utf-8")
    before = hashlib.sha256(QUESTIONS_CSV.read_bytes()).hexdigest()
    main(["--unit", "LBC-03:art-3", "--unit", "LBC-05:art-4", "--type", "version", "--model", "externe",
          "--judge-model", "judge:32b", "--reply-file", str(reply_file), "--out", str(out)])  # fmt: skip
    (row,) = read_candidates(out)
    assert row["attendus"] == "LBC-03:3 ; LBC-05:4" and row["modele_generateur"] == "externe"
    main(["--unit", "LBC-03:art-3", "--unit", "LBC-05:art-4", "--type", "version", "--model", "externe",
          "--judge-model", "judge:32b", "--reply-file", str(reply_file), "--out", str(out)])  # fmt: skip
    assert len(read_candidates(out)) == 1  # déjà écrite : comptée comme doublon
    assert hashlib.sha256(QUESTIONS_CSV.read_bytes()).hexdigest() == before


# --- Corrections d'audit ---

SHARED = "Formule factice commune aux deux dispositions."


def test_an_extract_also_found_in_another_provision_of_the_batch_is_unsupported():
    units = [unit("T-A", 3, f"{SHARED} Suite propre à la première."), unit("T-B", 5, f"{SHARED} Autre suite.")]
    extracts = {u["unit_id"]: SHARED for u in units}
    rows, report = generate(FakeLLM(reply(item(extraits=extracts))), units=units)
    assert rows == [] and report["unsupported"] == 1


def test_an_extract_of_one_provision_presented_as_coming_from_another_is_unsupported():
    extracts = {FIRST["unit_id"]: quote(FIRST), SECOND["unit_id"]: quote(FIRST)}
    rows, report = generate(FakeLLM(reply(item(extraits=extracts))))
    assert rows == [] and report["unsupported"] == 1


def test_an_extract_found_only_in_the_title_line_is_unsupported():
    title = "Article 3 : Titre factice assez long"
    titled = unit("T-A", 3, f"{title}\nCorps factice de la disposition imaginaire.")
    extracts = {titled["unit_id"]: title, SECOND["unit_id"]: quote(SECOND)}
    rows, report = generate(FakeLLM(reply(item(extraits=extracts))), units=[titled, SECOND])
    assert rows == [] and report["unsupported"] == 1


def renvoi_reply(question, article):
    first = unit("T-A", 3, f"Contenu factice qui renvoie à l'article {article} du même texte.")
    units = [first, unit("T-A", article)]
    return generate(FakeLLM(reply(item(question, units=units))), units=units, requested_type="renvoi")


@pytest.mark.parametrize(
    ("article", "question"),
    [(72, q) for q in (
        "Que dit l'art 72 ?", "Que dit l'article n° 72 ?", "Que dit la règle (72) ?",
        "Voir 71 ainsi que 72 : quelle règle ?", "Voir 71/72 : quelle règle ?", "Que dit le 72e ?",
        "Que dit l'article soixante-douze ?", "Que dit l'article Soixante douze ?",
        "Que prévoient les articles 70 à 75 ?",
    )] + [
        (1, "Que dit l'article premier ?"), (1, "Que dit l'article Ier ?"), (1, "Que dit l'article 1er ?"),
        (71, "Que dit l'article soixante et onze ?"), (80, "Que dit l'article quatre-vingts ?"),
        (91, "Que dit l'article quatre-vingt-onze ?"), (172, "Que dit l'article cent soixante-douze ?"),
        (200, "Que dit l'article deux cents ?"),
    ],
)  # fmt: skip
def test_the_target_number_is_rejected_however_it_is_written(article, question):
    rows, report = renvoi_reply(question, article)
    assert rows == [] and report["names_target"] == 1


@pytest.mark.parametrize(
    ("article", "question"),
    [(72, "Que dit l'article 7 ?"), (72, "Que vaut un montant de 172 unités ?"),
     (72, "Que dit l'article cent soixante-douze ?"), (12, "Que dit l'article soixante-douze ?"),
     (60, "Que dit la règle soixante-douze ?"), (1, "Quel premier contrôle un client subit-il au 1er janvier ?")],
)  # fmt: skip
def test_another_number_does_not_count_as_naming_the_target(article, question):
    rows, report = renvoi_reply(question, article)
    assert len(rows) == 1 and report["names_target"] == 0


def test_a_cross_reference_is_checked_on_the_text_and_not_only_on_the_article_number():
    first = unit("T-A", 3, "Contenu factice qui renvoie à l'article 4 du même texte.")
    assert_refused_without_call("T-B:art-4", units=[first, unit("T-B", 4)], requested_type="renvoi")


def test_two_provisions_of_the_same_article_give_one_expected_pair():
    units = [
        {**unit("T-A", 2, "Première définition factice, assez longue."), "unit_id": "T-A:art-2:def-1"},
        {**unit("T-A", 2, "Seconde définition factice, assez longue."), "unit_id": "T-A:art-2:def-2"},
        SECOND,
    ]
    (row,), _ = generate(FakeLLM(reply(item(units=units))), units=units)
    assert row["attendus"] == "T-A:2 ; T-B:5"
    assert row["texte_id"] == "T-A ; T-B" and row["article"] == "Article 2 ; Article 5"
    assert validate_questions([review(row)], {("T-A", 2), ("T-B", 5)}) == []


def test_a_multi_text_candidate_using_a_repealed_text_says_so_in_its_notes():
    units = [FIRST, unit("T-OLD", 1)]
    (row,), _ = generate(FakeLLM(reply(item(units=units))), units=units)
    assert row["notes"] == "à relire ; contient un texte abrogé : T-OLD"


def test_the_refusal_of_a_non_generable_type_is_a_complete_sentence():
    with pytest.raises(ValueError, match=r"refus \(invérifiable, D-034\) s'écrit à la main"):
        generate_candidates(FIRST, "refus", FakeLLM(), existing_questions=[], **MODELS)


@pytest.mark.parametrize("requested_type", ["multi-textes", "renvoi", "version"])
def test_the_instruction_carries_the_type_rule_and_the_status_of_each_provision(requested_type):
    first = unit("T-A", 3, "Contenu factice qui renvoie à l'article 1 du texte.")
    units = {"renvoi": [first, unit("T-A", 1)]}.get(requested_type, [first, unit("T-OLD", 1)])
    llm = FakeLLM(reply())
    generate(llm, units=units, requested_type=requested_type)
    (prompt,) = llm.prompts
    assert f"« {requested_type} »" in prompt and TYPE_RULES[requested_type] in prompt
    for provision in units:
        assert f"{provision['unit_id']} (statut : {STATUS[provision['texte_id']]})" in prompt


def test_naming_an_article_is_only_rejected_for_cross_reference_questions():
    rows, report = generate(FakeLLM(reply(item("Que change l'article 5 pour l'article 3 ?"))))
    assert len(rows) == 1 and report["names_target"] == 0


def test_an_extract_of_exactly_twenty_characters_is_accepted():
    extracts = {FIRST["unit_id"]: quote(FIRST), SECOND["unit_id"]: SECOND["texte"][-20:]}
    assert len(extracts[SECOND["unit_id"]].strip()) == 20
    rows, _ = generate(FakeLLM(reply(item(extraits=extracts))))
    assert len(rows) == 1
