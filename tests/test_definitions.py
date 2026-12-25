"""Tests des définitions comme dispositions (`src/ingest/dispositions.py`, ticket 04, D-015).

Les textes fabriqués sont minuscules ; les tests sur les vrais textes lisent
`corpus/processed/<id>/pages.jsonl` (non versionné) et sont sautés si le fichier est absent.
"""
import csv
import json
import pathlib

import pytest

from src.ingest.dispositions import structure_text
from src.ingest.structure import concatenate

ROOT = pathlib.Path(__file__).resolve().parent.parent


def make_pages(*texts: str) -> list[dict]:
    return [
        {"texte_id": "T", "page": i, "text": t, "ocr": False} for i, t in enumerate(texts, start=1)
    ]


def make_row(nb_articles: int) -> dict:
    return {
        "id": "T", "emetteur": "Émetteur fictif", "type": "loi", "numero": "7",
        "date_adoption": "2020-01-01", "assujettis": "banques", "nb_articles": str(nb_articles),
    }  # fmt: skip


def definitions_of(body: str, nb_articles: int = 2):
    """Texte fabriqué : article 1 ordinaire, puis article 2 « Définitions » avec `body`."""
    pages = make_pages(f"Article premier. - Objet\nTexte.\nArticle 2. - Définitions\n{body}")
    return structure_text(pages, make_row(nb_articles))


def defs(result) -> list[dict]:
    return [d for d in result.dispositions if ":def-" in d["unit_id"]]


def real_text(texte_id: str):
    path = ROOT / "corpus" / "processed" / texte_id / "pages.jsonl"
    if not path.exists():
        pytest.skip(f"cache absent (non versionné) : {path}")
    pages = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    with open(ROOT / "corpus" / "inventaire.csv", encoding="utf-8", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["id"] == texte_id)
    return pages, row


# 1. Numéro seul sur sa ligne, terme à la ligne suivante
def test_number_alone_on_its_line_with_the_term_on_the_next_line_gives_def_1():
    result = definitions_of("Aux fins de la loi :\n1.\nAcronyme : sens.\n2.\nBanque : autre.\n")
    assert [(d["unit_id"], d["terme"]) for d in defs(result)] == [
        ("T:art-2:def-1", "Acronyme"),
        ("T:art-2:def-2", "Banque"),
    ]


# 2. Numéro et terme sur la même ligne
def test_number_and_term_on_the_same_line_give_def_11():
    result = definitions_of("11. Terme : sens de ce terme.\n12. Autre : sens.\n")
    assert [(d["unit_id"], d["terme"]) for d in defs(result)][0] == ("T:art-2:def-11", "Terme")


# 3. « 1 O. » lu 10 ; 9 et 10 ne fusionnent pas
def test_ocr_number_1_O_is_read_as_10_and_does_not_merge_with_9():
    body = "".join(f"{k}. T{k} : sens.\n" for k in range(1, 10)) + "1 O. Dix : sens.\n"
    result = definitions_of(body)
    assert [d["unit_id"] for d in defs(result)][-2:] == ["T:art-2:def-9", "T:art-2:def-10"]
    assert result.report == []


# 4. Une liste dans une définition ne crée pas de définition
def test_inner_lists_with_parenthesis_or_roman_numerals_create_no_definition():
    body = "1. Terme : sens :\n1) premier point\ni. second point\nii. troisième\n2. Autre : sens.\n"
    result = definitions_of(body)
    assert [d["unit_id"] for d in defs(result)] == ["T:art-2:def-1", "T:art-2:def-2"]


# 5. Hors de l'article « Définitions », « 1. » ne découpe rien
def test_numbered_line_in_an_ordinary_article_cuts_nothing():
    pages = make_pages("Article premier. - Objet\n1. Premier point : x\n2. Second point : y\n")
    result = structure_text(pages, make_row(1))
    assert [d["unit_id"] for d in result.dispositions] == ["T:art-1"]


# 6. Le chapeau garde l'identifiant de l'article
def test_preamble_of_the_article_keeps_the_article_id_and_has_no_term():
    result = definitions_of("Aux fins de la loi, on entend par :\n1. Terme : sens.\n")
    chapeau = next(d for d in result.dispositions if d["unit_id"] == "T:art-2")
    assert chapeau["article"] == 2
    assert chapeau["terme"] is None
    assert chapeau["texte"].endswith("on entend par :\n")


# 7. Champs d'une définition et de son chunk
def test_definition_has_article_term_citable_part_and_its_chunk_covers_article_2():
    result = definitions_of("Intro :\n1. Terme : sens.\n")
    article = next(d for d in result.dispositions if d["unit_id"] == "T:art-2")
    definition = defs(result)[0]
    assert (definition["article"], definition["terme"], definition["citable"]) == (2, "Terme", True)
    assert definition["partie"] == article["partie"]
    assert definition["intitule"] == "Définitions"
    chunk = next(c for c in result.chunks if c["unit_id"] == "T:art-2:def-1")
    assert chunk["articles"] == [2]
    assert chunk["terme"] == "Terme"
    assert chunk["chunk_id"] == "T:art-2:def-1#1"


# 8. Définitions à tirets : numérotées par ordre d'apparition
def test_dash_definitions_are_numbered_by_order_of_appearance_and_flagged_as_assigned():
    body = "Intro :\n– Alpha : sens.\n- Beta : sens.\n– Gamma : sens.\n"
    result = definitions_of(body)
    assert [(d["unit_id"], d["terme"], d["numero_attribue"]) for d in defs(result)] == [
        ("T:art-2:def-1", "Alpha", True),
        ("T:art-2:def-2", "Beta", True),
        ("T:art-2:def-3", "Gamma", True),
    ]


def test_definitions_numbered_by_the_text_are_not_flagged_and_other_dispositions_neither():
    result = definitions_of("1. Alpha : sens.\n")
    assert all(d["numero_attribue"] is False for d in result.dispositions)


# 9. Normalisation du terme
def test_term_runs_to_the_first_colon_with_edge_and_inner_whitespace_normalised():
    body = "1. Acte terroriste\xa0: sens.\n2.\nProduits\nd'une\nactivité\ncriminelle : sens.\n"
    terms = [d["terme"] for d in defs(definitions_of(body))]
    assert terms == ["Acte terroriste", "Produits d'une activité criminelle"]


# 10. Suite à trou : rapport non vide, aucun chunk
def test_gap_in_the_numbering_gives_a_report_naming_the_missing_number_and_no_chunk():
    result = definitions_of("1. A : x.\n2. B : y.\n4. D : z.\n")
    assert any("manquant : 3" in line for line in result.report)
    assert result.chunks == []


# 11. Article « Définitions » sans définition repérée
def test_definitions_article_without_any_definition_gives_a_report_and_no_chunk():
    result = definitions_of("Aucune liste ici.\n")
    assert result.report != []
    assert result.chunks == []


# 12. Reconstitution sans perte
def test_preamble_and_definitions_rebuild_the_article_without_gap_or_overlap():
    pages = make_pages("Article premier. - Objet\nTexte.\nArticle 2. - Définitions\nIntro :\n1. A : x.\n",
                       "2. B : y.\n– pas une définition ici\nArticle 3. - Suite\nz\n")  # fmt: skip
    result = structure_text(pages, make_row(3))
    text, _ = concatenate(pages)
    ds = result.dispositions
    assert ds[0]["start"] == 0 and ds[-1]["end"] == len(text)
    assert all(a["end"] == b["start"] for a, b in zip(ds, ds[1:]))
    assert "".join(d["texte"] for d in ds) == text
    assert [d["unit_id"] for d in ds] == [
        "T:art-1", "T:art-2", "T:art-2:def-1", "T:art-2:def-2", "T:art-3",
    ]  # fmt: skip


# 13. Évaluation : un chunk de définition compte comme son article
def test_definition_chunk_at_rank_1_counts_as_its_article_for_recall_and_mrr():
    from src.eval.metrics import mrr, recall_at_k
    from src.eval.run import chunk_pairs

    chunk = next(c for c in definitions_of("1. A : x.\n").chunks if c["unit_id"] == "T:art-2:def-1")
    ranked = [chunk_pairs(chunk)]
    assert recall_at_k({("T", 2)}, ranked, k=10) == 1.0
    assert mrr({("T", 2)}, ranked, k=10) == 1.0


# --- Vrais textes (cache non versionné) -------------------------------------------------
REAL_DEFINITIONS = {"LBC-01": (2, 64), "LBC-03": (2, 27), "LBC-04": (2, 30), "LBC-05": (1, 16)}


# 14. Articles de définitions
@pytest.mark.parametrize("texte_id", ["LBC-01", "LBC-02", "LBC-03", "LBC-04", "LBC-05", "LBC-06"])
def test_real_definitions_articles_are_exactly_the_expected_ones(texte_id):
    result = structure_text(*real_text(texte_id))
    articles = {d["article"] for d in defs(result)}
    expected = {REAL_DEFINITIONS[texte_id][0]} if texte_id in REAL_DEFINITIONS else set()
    assert articles == expected


# 15. Suites continues et reste inchangé
@pytest.mark.parametrize("texte_id, article, count", [(t, a, n) for t, (a, n) in REAL_DEFINITIONS.items()])
def test_real_definitions_form_a_continuous_sequence_with_empty_report(texte_id, article, count):
    result = structure_text(*real_text(texte_id))
    assert [d["unit_id"] for d in defs(result)] == [
        f"{texte_id}:art-{article}:def-{k}" for k in range(1, count + 1)
    ]
    assert result.report == []
    assert result.chunks != []


@pytest.mark.parametrize("texte_id", ["LBC-01", "LBC-02", "LBC-03", "LBC-04", "LBC-05", "LBC-06"])
def test_real_text_without_definitions_split_keeps_articles_and_annexes_of_ticket_03(texte_id):
    result = structure_text(*real_text(texte_id))
    plain = [d["unit_id"] for d in result.dispositions if ":def-" not in d["unit_id"]]
    assert len(plain) == len(set(plain))
    assert sum(":annexe-" in u for u in plain) == {"LBC-01": 1, "LBC-03": 2, "LBC-04": 2, "LBC-05": 1}.get(texte_id, 0)
    assert sum(":art-" in u for u in plain) == int(real_text(texte_id)[1]["nb_articles"])


# 16. Termes connus
@pytest.mark.parametrize(
    "texte_id, unit_id, term",
    [
        ("LBC-01", "LBC-01:art-2:def-50", "PPE"),
        ("LBC-01", "LBC-01:art-2:def-52", "Produits d'une activité criminelle"),
        ("LBC-03", "LBC-03:art-2:def-10", "Etablissements de crédit"),
    ],
)
def test_real_definition_terms_are_exact(texte_id, unit_id, term):
    result = structure_text(*real_text(texte_id))
    assert next(d for d in result.dispositions if d["unit_id"] == unit_id)["terme"] == term


# Constats d'audit du ticket 04 : gardes de la règle non couvertes par les points validés
def test_sub_numbering_and_long_numbers_inside_a_definition_create_no_definition():
    result = definitions_of("On entend par :\n1. A : x\n2.1. sous-point\n2023. une année\n2. B : y.\n")
    assert [d["unit_id"] for d in defs(result)] == ["T:art-2:def-1", "T:art-2:def-2"]
    assert result.report == []


def test_title_that_only_contains_definitions_is_not_split():
    pages = make_pages(
        "Article premier. - Objet\nTexte.\nArticle 2. - Définitions et abréviations\n"
        "On entend par :\n1. A : x.\n2. B : y.\n"
    )
    result = structure_text(pages, make_row(2))
    assert defs(result) == []


def test_definition_without_colon_takes_its_first_line_as_term():
    result = definitions_of("On entend par :\n1. Alpha\nsens sans deux-points.\n2. B : y.\n")
    assert defs(result)[0]["terme"] == "Alpha"
