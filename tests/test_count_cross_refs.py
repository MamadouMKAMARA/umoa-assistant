"""Extraction des renvois entre articles (scripts/count_cross_refs.py)."""

import pytest

from scripts.count_cross_refs import OUTSIDE, build_table, extract_refs


@pytest.mark.parametrize(
    ("text", "texte_id", "expected"),
    [
        ("visées aux articles 16 à 18, 20 et 21.", "LBC-01", [16, 17, 18, 20, 21]),
        ("aux articles 26 et 35 à 38.", "LBC-01", [26, 35, 36, 37, 38]),
        ("au point a) de l'article 3 alinéa 2, lorsque", "LBC-01", [3]),
        ("de l’article\n60 et de l'article 64", "LBC-01", [60, 64]),
        ("Article 72. - Obligation de déclaration", "LBC-01", []),
        ("des dispositions du présent article", "LBC-01", []),
    ],
)
def test_numbers_in_the_same_text(text, texte_id, expected):
    assert extract_refs(text, texte_id) == [(texte_id, number) for number in expected]


def test_reference_to_the_uniform_law_points_to_the_law():
    text = "Pour l'application de l'article 2, point 26 h) de la Loi uniforme, les personnes"
    assert extract_refs(text, "LBC-02") == [("LBC-01", 2)]
    text = "aux articles 17 point h), 54 et 74 de la Loi uniforme relative à la lutte"
    assert extract_refs(text, "LBC-06") == [("LBC-01", 17), ("LBC-01", 54), ("LBC-01", 74)]


def test_other_laws_are_outside_the_corpus():
    assert extract_refs("l'article 30 des Statuts de la BCEAO", "LBC-03") == [(OUTSIDE, 30)]
    # L'instruction de 2017 vise la loi uniforme précédente, absente du corpus.
    assert extract_refs("l'article 5 de la Loi uniforme", "LBC-05") == [(OUTSIDE, 5)]


def test_table_ignores_self_references_unknown_articles_and_non_citable_units():
    def chunk(article, text, citable=True):
        return {"texte_id": "LBC-01", "articles": [article], "texte": text, "citable": citable}

    chunks = [chunk(1, "voir l'article 2 et l'article 1"), chunk(2, "voir l'article 99"),
              chunk(3, "voir l'article 1", citable=False)]
    table, outside = build_table(chunks)
    assert table == {("LBC-01", 1): {("LBC-01", 2)}, ("LBC-01", 2): set()}
    assert outside == {("LBC-01", 2)}
