"""Tests du découpage par disposition (`src/ingest/dispositions.py`, ticket 03, D-015).

Le point d'entrée `structure_text` est pur : les tests fabriquent de minuscules pages et
une ligne d'inventaire. Les tests sur les vrais textes lisent
`corpus/processed/<id>/pages.jsonl` (non versionné) et sont sautés si le fichier est absent.
"""
import builtins
import csv
import hashlib
import json
import pathlib

import pytest

from src.ingest.dispositions import structure_text
from src.ingest.structure import concatenate


def make_pages(*texts: str) -> list[dict]:
    return [
        {"texte_id": "T-01", "page": i, "text": t, "ocr": False}
        for i, t in enumerate(texts, start=1)
    ]


def make_row(nb_articles: int) -> dict:
    return {
        "id": "T-01",
        "emetteur": "Émetteur fictif",
        "type": "loi",
        "numero": "7",
        "date_adoption": "2020-01-01",
        "assujettis": "banques ; casinos",
        "nb_articles": str(nb_articles),
    }


TWO_ARTICLES = make_pages("Article premier. - Objet\nPremier.\nArticle 2. - Champ\nSecond.\n")


# 1. Fonction pure : mêmes entrées, même résultat, aucune lecture sur le disque
def test_structure_text_is_pure_and_reads_nothing_from_disk(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("lecture sur le disque interdite")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(pathlib.Path, "read_text", forbidden)
    monkeypatch.setattr(pathlib.Path, "read_bytes", forbidden)
    first = structure_text(TWO_ARTICLES, make_row(2))
    second = structure_text(TWO_ARTICLES, make_row(2))
    assert first == second
    assert [d["unit_id"] for d in first.dispositions] == ["T-01:art-1", "T-01:art-2"]


# --- Vrais textes (cache non versionné) -------------------------------------------------

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXT_IDS = ["LBC-01", "LBC-02", "LBC-03", "LBC-04", "LBC-05", "LBC-06"]


def real_text(texte_id: str):
    """(pages, ligne d'inventaire) du vrai texte ; saute le test si le cache est absent."""
    path = ROOT / "corpus" / "processed" / texte_id / "pages.jsonl"
    if not path.exists():
        pytest.skip(f"cache absent (non versionné) : {path}")
    pages = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    with open(ROOT / "corpus" / "inventaire.csv", encoding="utf-8", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["id"] == texte_id)
    return pages, row


def unit_ids(result, kind: str) -> list[str]:
    """Identifiants des dispositions d'un genre ; les définitions (`:def-`) sont à part (ticket 04)."""
    return [
        d["unit_id"]
        for d in result.dispositions
        if d["unit_id"].split(":")[1].startswith(kind) and ":def-" not in d["unit_id"]
    ]


# 2. Articles : nombre, identifiants dans l'ordre, rapport sans écart
@pytest.mark.parametrize(
    "texte_id, count",
    [("LBC-01", 207), ("LBC-02", 10), ("LBC-03", 22), ("LBC-04", 31), ("LBC-05", 16), ("LBC-06", 5)],
)
def test_real_text_has_the_expected_articles_numbered_in_order_with_empty_report(texte_id, count):
    result = structure_text(*real_text(texte_id))
    assert unit_ids(result, "art-") == [f"{texte_id}:art-{n}" for n in range(1, count + 1)]
    assert result.report == []


@pytest.mark.parametrize("header", ["Article premier. - Objet", "Article 1er. - Objet"])
def test_article_premier_and_1er_both_give_art_1(header):
    result = structure_text(make_pages(f"{header}\nTexte.\n"), make_row(1))
    assert [d["unit_id"] for d in result.dispositions] == ["T-01:art-1"]


# 3. Annexes
@pytest.mark.parametrize(
    "texte_id, annexes",
    [("LBC-01", 1), ("LBC-02", 0), ("LBC-03", 2), ("LBC-04", 2), ("LBC-05", 1), ("LBC-06", 0)],
)
def test_real_text_has_the_annexes_the_inventory_notes(texte_id, annexes):
    result = structure_text(*real_text(texte_id))
    assert unit_ids(result, "annexe-") == [f"{texte_id}:annexe-{k}" for k in range(1, annexes + 1)]


@pytest.mark.parametrize("header", ["ANNEXE. - Liste", "ANNEXE  : Liste", "ANNEXE"])
def test_annex_without_number_becomes_annexe_1(header):
    result = structure_text(make_pages(f"Article premier. - Objet\nTexte.\n{header}\nContenu.\n"), make_row(1))
    assert unit_ids(result, "annexe-") == ["T-01:annexe-1"]


def test_two_numbered_annexes_give_annexe_1_and_annexe_2():
    pages = make_pages("Article premier. - Objet\nTexte.\nANNEXE 1 : A\nx\nANNEXE 2: B\ny\n")
    result = structure_text(pages, make_row(1))
    assert unit_ids(result, "annexe-") == ["T-01:annexe-1", "T-01:annexe-2"]


def test_annexe_mention_in_the_table_of_contents_does_not_create_an_annex():
    pages = make_pages("SOMMAIRE\nANNEXE\nArticle premier. - Objet\nTexte.\n")
    assert unit_ids(structure_text(pages, make_row(1)), "annexe-") == []


def test_lbc01_table_of_contents_annexe_creates_no_annex_and_the_real_one_is_on_page_85():
    pages, row = real_text("LBC-01")
    result = structure_text(pages, row)
    assert unit_ids(result, "annexe-") == ["LBC-01:annexe-1"]  # pas celle du sommaire (p. 4)
    assert by_id(result, "LBC-01:annexe-1")["pages"] == [85]


# Limites connues, documentées par des tests de caractérisation (comportement actuel)
def test_known_limit_annexe_line_inside_an_annex_creates_an_extra_annex():
    pages = make_pages("Article premier. - Objet\nx\nANNEXE 1 : A\nx\nANNEXE 1 (suite)\ny\n")
    result = structure_text(pages, make_row(1))
    assert unit_ids(result, "annexe-") == ["T-01:annexe-1", "T-01:annexe-2"]


def test_known_limit_uppercase_annexe_at_line_start_in_an_article_body_cuts_the_article():
    pages = make_pages("Article premier. - Objet\nPar ANNEXE\nANNEXE du présent article\nsuite.\n")
    result = structure_text(pages, make_row(1))
    assert unit_ids(result, "annexe-") == ["T-01:annexe-1"]
    assert by_id(result, "T-01:art-1")["texte"] == "Article premier. - Objet\nPar ANNEXE\n"


# 4. Préambule et citabilité
def by_id(result, unit_id: str) -> dict:
    return next(d for d in result.dispositions if d["unit_id"] == unit_id)


def test_preamble_is_not_citable_while_articles_and_annexes_are():
    pages = make_pages("Vu la loi.\nArticle premier. - Objet\nTexte.\nANNEXE\nListe.\n")
    result = structure_text(pages, make_row(1))
    assert [d["unit_id"] for d in result.dispositions] == [
        "T-01:preambule", "T-01:art-1", "T-01:annexe-1",
    ]  # fmt: skip
    assert [d["citable"] for d in result.dispositions] == [False, True, True]


def test_text_starting_with_an_article_has_no_preamble():
    result = structure_text(TWO_ARTICLES, make_row(2))
    assert not any(d["unit_id"].endswith(":preambule") for d in result.dispositions)


# 5. Intitulé de l'article
def title_of(header_and_body: str) -> str:
    pages = make_pages(f"{header_and_body}\n")
    return by_id(structure_text(pages, make_row(1)), "T-01:art-1")["intitule"]


@pytest.mark.parametrize(
    "header, expected",
    [
        ("Article premier. - Objet\nCorps.", "Objet"),
        ("Article 1 : Champ d'application\nCorps.", "Champ d'application"),
        ("Article 1 ; Système d'information \nCorps.", "Système d'information"),
    ],
)
def test_title_is_read_on_the_header_line_after_the_separator(header, expected):
    assert title_of(header) == expected


def test_title_is_read_on_the_next_line_when_it_starts_with_a_colon():
    assert title_of("Article1\n: Seuil applicable\nCorps.") == "Seuil applicable"


def test_title_without_separator_on_the_next_line_is_read_from_that_line():
    assert title_of("Article 1 \nRapport de mise en œuvre \nSuite du corps.") == "Rapport de mise en œuvre"


# Recollage des intitulés écrits sur plusieurs lignes (constat 1 de l'audit)
@pytest.mark.parametrize(
    "body",
    [
        "Article 1. - Objet de la loi\nsuite de l'intitulé\nCorps.",  # en-tête sur la ligne
        "Article 1 \nObjet de la loi\nsuite de l'intitulé\nCorps.",  # intitulé ligne suivante
        "Article 1 : Objet de la loi \n  suite de l'intitulé \nCorps.",  # espaces superflus
    ],
)
def test_lowercase_short_following_line_is_glued_to_the_title(body):
    assert title_of(body) == "Objet de la loi suite de l'intitulé"


def test_following_line_starting_with_an_uppercase_letter_is_never_glued():
    assert title_of("Article 1. - Objet\nLa présente loi a pour objet.") == "Objet"


def test_long_lowercase_following_line_is_body_text_and_is_not_glued():
    long_line = "l'institution financière " + "assure une vigilance " * 4
    assert len(long_line.strip()) >= 90
    assert title_of(f"Article 1. - Objet\n{long_line}\nCorps.") == "Objet"


def test_at_most_two_following_lines_are_glued():
    assert title_of("Article 1. - Un\ndeux\ntrois\nquatre\nCorps.") == "Un deux trois"


def test_glue_works_with_a_curly_apostrophe_in_the_following_line():
    assert title_of("Article 1. - Objet\nd’une loi\nCorps.") == "Objet d’une loi"


def test_preamble_and_annex_have_an_empty_title():
    result = structure_text(make_pages("Vu.\nArticle premier. - Objet\nx\nANNEXE : Liste\ny\n"), make_row(1))
    assert by_id(result, "T-01:preambule")["intitule"] == ""
    assert by_id(result, "T-01:annexe-1")["intitule"] == ""


@pytest.mark.parametrize(
    "texte_id, number, expected",
    [
        ("LBC-01", 1, "Objet"),
        ("LBC-03", 6, "Système d'information"),
        (
            "LBC-02", 2,
            "Seuil applicable pour l'assujettissement des autres personnes physiques et morales "
            "négociants de biens en qualité d’EPNFD",
        ),
        (
            "LBC-03", 17,
            "Rapport de mise en œuvre du dispositif de LBC/FT/FP des agréés de change manuel",
        ),
        # Corps de texte qui commence par une minuscule, trop long pour être un intitulé.
        ("LBC-04", 23, "Obligation de vigilance constante sur les opérations de la clientèle"),
    ],
)  # fmt: skip
def test_real_article_titles_are_exact(texte_id, number, expected):
    title = by_id(structure_text(*real_text(texte_id)), f"{texte_id}:art-{number}")["intitule"]
    assert title == expected


@pytest.mark.parametrize(
    "texte_id, number, ending",
    [
        ("LBC-02", 3, "par les institutions financières"),
        ("LBC-04", 20, "client personne physique"),
        ("LBC-05", 4, "et du financement du terrorisme"),
        ("LBC-01", 185, "en vue du blanchiment de capitaux"),
        # La plus longue suite réelle (70 caractères) : elle fixe le seuil minimal.
        ("LBC-01", 123, "sur les personnes morales, les constructions juridiques et leurs bénéficiaires effectifs"),
    ],
)
def test_real_multiline_article_titles_are_glued(texte_id, number, ending):
    title = by_id(structure_text(*real_text(texte_id)), f"{texte_id}:art-{number}")["intitule"]
    assert title.endswith(ending)
    assert "\n" not in title


@pytest.mark.parametrize("texte_id", TEXT_IDS)
def test_no_real_title_is_unreasonably_long(texte_id):
    result = structure_text(*real_text(texte_id))
    longest = max(len(d["intitule"]) for d in result.dispositions)
    assert longest <= 200


# 6. Couverture : sans trou ni recouvrement, et le texte entier est redonné
def assert_full_coverage(pages, result):
    text, _ = concatenate(pages)
    ds = result.dispositions
    assert ds[0]["start"] == 0
    assert ds[-1]["end"] == len(text)
    assert all(a["end"] == b["start"] for a, b in zip(ds, ds[1:]))
    assert all(d["start"] < d["end"] for d in ds)
    assert "".join(d["texte"] for d in ds) == text
    assert all(d["texte"] == text[d["start"] : d["end"]] for d in ds)


def test_fabricated_text_is_covered_without_gap_or_overlap():
    pages = make_pages("Vu.\nArticle premier. - Objet\nx\n", "Article 2. - Champ\ny\nANNEXE 1 : A\nz\nANNEXE 2 : B\nw\n")
    assert_full_coverage(pages, structure_text(pages, make_row(2)))


@pytest.mark.parametrize("texte_id", TEXT_IDS)
def test_real_text_is_covered_without_gap_or_overlap(texte_id):
    pages, row = real_text(texte_id)
    assert_full_coverage(pages, structure_text(pages, row))


# 7. Contrôle de structure
MISSING_ARTICLE_3 = make_pages(
    "Article premier. - A\nx\nArticle 2. - B\ny\nArticle 4. - D\nz\n"
)


def test_text_missing_article_3_has_a_failing_report_naming_it_and_yields_no_chunk():
    result = structure_text(MISSING_ARTICLE_3, make_row(4))
    assert any("manquant : 3" in line for line in result.report)
    assert result.chunks == []


def test_complete_text_has_an_empty_report_and_one_chunk_per_disposition():
    result = structure_text(TWO_ARTICLES, make_row(2))
    assert result.report == []
    assert [c["unit_id"] for c in result.chunks] == ["T-01:art-1", "T-01:art-2"]


# 8. Contenu exact d'un chunk
def test_chunk_has_exactly_the_agreed_fields_with_their_values():
    pages = make_pages("Vu.\nArticle premier. - Objet\nDébut", "suite.\nANNEXE\nListe.\n")
    result = structure_text(pages, make_row(1))
    article = next(c for c in result.chunks if c["unit_id"] == "T-01:art-1")
    texte = "Article premier. - Objet\nDébut\nsuite.\n"
    assert article == {
        "chunk_id": "T-01:art-1#1",
        "unit_id": "T-01:art-1",
        "content_sha": hashlib.sha256(texte.encode("utf-8")).hexdigest(),
        "texte_id": "T-01",
        "terme": None,
        "citable": True,
        "articles": [1],
        "parties": ["dispositif"],
        "pages": [1, 2],
        "chemin": "",
        "renvois": [],
        "texte": texte,
        "start": 4,  # « Vu.\n » fait 4 caractères
        "end": 4 + len(texte),
        "emetteur": "Émetteur fictif",
        "type_texte": "loi",
        "numero": "7",
        "date": "2020-01-01",
        "assujettis": ["banques", "casinos"],
    }


def test_preamble_and_annex_chunks_have_no_article_and_their_own_part():
    pages = make_pages("Vu.\nArticle premier. - Objet\nx\nANNEXE\nListe.\n")
    chunks = {c["unit_id"]: c for c in structure_text(pages, make_row(1)).chunks}
    preamble, annex = chunks["T-01:preambule"], chunks["T-01:annexe-1"]
    assert (preamble["articles"], preamble["parties"]) == ([], ["préambule"])
    assert (annex["articles"], annex["parties"]) == ([], ["annexe"])
    assert preamble["citable"] is False


# 9. Stabilité des identifiants et des empreintes
def shas(result) -> dict:
    return {c["chunk_id"]: c["content_sha"] for c in result.chunks}


def test_ids_and_content_shas_are_identical_from_one_call_to_the_next():
    pages = make_pages("Vu.\nArticle premier. - Objet\nx\nArticle 2. - B\ny\nANNEXE\nz\n")
    assert shas(structure_text(pages, make_row(2))) == shas(structure_text(pages, make_row(2)))


def test_changing_one_character_in_an_article_changes_only_its_content_sha():
    before = shas(structure_text(make_pages("Article premier. - A\nx\nArticle 2. - B\ny\n"), make_row(2)))
    after = shas(structure_text(make_pages("Article premier. - A\nx\nArticle 2. - B\nz\n"), make_row(2)))
    assert after["T-01:art-1#1"] == before["T-01:art-1#1"]
    assert after["T-01:art-2#1"] != before["T-01:art-2#1"]
