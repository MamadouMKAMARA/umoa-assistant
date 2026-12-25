"""Tests du repérage des parties et des articles (`src/ingest/structure.py`, D-014).

Les fonctions sont pures : les tests fabriquent de minuscules listes de pages. Les tests
sur les vrais textes lisent `corpus/processed/<id>/pages.jsonl` (non versionné) et sont
sautés si le fichier est absent.
"""
import csv
import json
from pathlib import Path

import pytest

from src.ingest.structure import check_articles, concatenate, locate_parts

ROOT = Path(__file__).resolve().parent.parent


def _pages(*texts: str) -> list[dict]:
    return [
        {"texte_id": "T", "page": i, "text": t, "ocr": False}
        for i, t in enumerate(texts, start=1)
    ]


def _articles(spans):
    return [s.article for s in spans if s.article is not None]


def test_article_headers_are_recognised_in_all_spellings_with_leading_spaces():
    pages = _pages(
        "Article premier\ntexte\nArticle 1er\ntexte\n   ARTICLE 3\ntexte\n  Article 12\ntexte\n"
    )
    _, spans = locate_parts(pages)
    assert _articles(spans) == [1, 1, 3, 12]


def test_article_number_glued_by_ocr_is_recognised():
    _, spans = locate_parts(_pages("Article premier\ntexte\nArticle2\ntexte\n"))
    assert _articles(spans) == [1, 2]


def test_cross_references_in_the_middle_of_a_line_are_not_headers():
    pages = _pages(
        "Article premier\nconformément à l'article 54 de la loi,\n"
        "en ses articles 2, 17 et suivants, prévues à\narticle 5 ci-dessous.\n"
    )
    _, spans = locate_parts(pages)
    assert _articles(spans) == [1]


def test_everything_before_the_first_article_is_one_preamble_span():
    pages = _pages("Vu la loi.\nVu le traité.\n", "Article premier\ntexte\n")
    text, spans = locate_parts(pages)
    assert (spans[0].part, spans[0].article) == ("préambule", None)
    assert text[spans[0].start : spans[0].end] == "Vu la loi.\nVu le traité.\n"
    assert [s.part for s in spans].count("préambule") == 1


def test_annex_opens_at_first_uppercase_annexe_after_article_one_and_runs_to_the_end():
    pages = _pages(
        "SOMMAIRE\nANNEXE\n",  # sommaire : avant l'article premier, reste dans le préambule
        "Article premier\ntexte\nvoir l'Annexe 2 ci-dessous\nArticle 2\ntexte\n",
        "ANNEXE 1\nquestionnaire\nArticle 9\nfin\n",
    )
    text, spans = locate_parts(pages)
    parts = [(s.part, s.article) for s in spans]
    assert parts == [("préambule", None), ("dispositif", 1), ("dispositif", 2), ("annexe", None)]
    annex = spans[-1]
    assert text[annex.start : annex.end].startswith("ANNEXE 1\n")
    assert annex.end == len(text)
    assert text[spans[0].start : spans[0].end].endswith("ANNEXE\n")


def _assert_full_coverage(text, spans):
    assert spans[0].start == 0
    assert spans[-1].end == len(text)
    for before, after in zip(spans, spans[1:]):
        assert before.end == after.start
    assert "".join(text[s.start : s.end] for s in spans) == text


def test_spans_cover_the_whole_text_without_gap_or_overlap():
    pages = _pages(
        "Préambule.\nArticle premier\ntexte\n",
        "Article 2\ntexte\nANNEXE\ntableau\n",
    )
    text, spans = locate_parts(pages)
    _assert_full_coverage(text, spans)


def test_article_starting_at_top_of_page_3_carries_page_3_and_last_article_keeps_signature():
    pages = _pages(
        "Préambule.\n",
        "Article premier\ntexte\n",
        "Article 2\ntexte\nFait à Dakar, le 1er jour.\n",
        "ANNEXE\ntableau\n",
    )
    text, spans = locate_parts(pages)
    by_article = {s.article: s for s in spans if s.article}
    assert by_article[1].page == 2
    assert by_article[2].page == 3
    last = by_article[2]
    assert text[last.start : last.end].endswith("Fait à Dakar, le 1er jour.\n")
    assert text[last.end :].startswith("ANNEXE")


def test_text_without_any_article_header_is_a_single_preamble_span():
    text, spans = locate_parts(_pages("Un texte sans article.\n", "Suite.\n"))
    assert [(s.part, s.article, s.start, s.end) for s in spans] == [
        ("préambule", None, 0, len(text))
    ]


def _numbered_pages(numbers_by_page: dict[int, list[int]]) -> list[dict]:
    """Une page par clé ; chaque page contient les en-têtes listés."""
    last = max(numbers_by_page)
    return _pages(
        *("".join(f"Article {n}\ntexte\n" for n in numbers_by_page.get(p, [])) or "texte\n"
          for p in range(1, last + 1))
    )


def test_report_names_missing_article_and_the_page_of_the_previous_one():
    _, spans = locate_parts(_numbered_pages({1: [1, 2], 2: [3], 3: [5]}))
    report = check_articles(spans, expected=5)
    assert any("manquant : 4" in line and "p. 2" in line for line in report)


def test_report_names_duplicated_article_with_both_pages():
    _, spans = locate_parts(_numbered_pages({1: [1, 2], 2: [3, 4, 5], 3: [5]}))
    report = check_articles(spans, expected=5)
    assert any("en double : 5" in line and "p. 2" in line and "p. 3" in line for line in report)


def test_locate_parts_can_also_return_the_page_starts_of_concatenate():
    pages = _pages("Article premier\nx", "y\nArticle 2\nz\n")
    text, spans, page_starts = locate_parts(pages, with_page_starts=True)
    assert (text, page_starts) == concatenate(pages)
    assert spans == locate_parts(pages)[1]


def test_public_aliases_of_the_header_regexes_are_the_phase1_ones():
    from src.ingest import structure

    assert structure.ARTICLE_RE is structure._ARTICLE_RE
    assert structure.ANNEX_RE is structure._ANNEX_RE


def test_report_is_empty_when_articles_are_exactly_one_to_expected():
    _, spans = locate_parts(_numbered_pages({1: [1, 2], 2: [3]}))
    assert check_articles(spans, expected=3) == []


# --- Vrais textes (cache non versionné) -------------------------------------------------

TEXT_IDS = ["LBC-01", "LBC-02", "LBC-03", "LBC-04", "LBC-05", "LBC-06"]
WITH_ANNEX = {"LBC-01", "LBC-03", "LBC-04", "LBC-05"}


def _real_pages(texte_id: str) -> list[dict]:
    path = ROOT / "corpus" / "processed" / texte_id / "pages.jsonl"
    if not path.exists():
        pytest.skip(f"cache absent (non versionné) : {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _expected_articles(texte_id: str) -> int:
    with open(ROOT / "corpus" / "inventaire.csv", encoding="utf-8", newline="") as f:
        return int(next(r for r in csv.DictReader(f) if r["id"] == texte_id)["nb_articles"])


@pytest.mark.parametrize("texte_id", TEXT_IDS)
def test_real_text_has_inventory_article_count_numbered_one_to_n_with_empty_report(texte_id):
    _, spans = locate_parts(_real_pages(texte_id))
    expected = _expected_articles(texte_id)
    assert _articles(spans) == list(range(1, expected + 1))
    assert check_articles(spans, expected) == []


@pytest.mark.parametrize("texte_id", TEXT_IDS)
def test_real_text_has_an_annex_exactly_where_the_inventory_says(texte_id):
    _, spans = locate_parts(_real_pages(texte_id))
    has_annex = any(s.part == "annexe" for s in spans)
    assert has_annex == (texte_id in WITH_ANNEX)


def test_lbc01_table_of_contents_annexe_on_page_4_stays_in_the_preamble():
    pages = _real_pages("LBC-01")
    assert any(
        line.startswith("ANNEXE") for line in pages[3]["text"].splitlines()
    ), "le sommaire (p. 4) devrait contenir une ligne ANNEXE"
    text, spans = locate_parts(pages)
    preamble = spans[0]
    _, page_starts = concatenate(pages)
    page4_start = page_starts[3][0]
    assert preamble.part == "préambule"
    assert preamble.end > page4_start + len(pages[3]["text"]) - 1  # couvre toute la p. 4
    annex = next(s for s in spans if s.part == "annexe")
    assert annex.page > 4


def test_report_flags_article_out_of_order_with_its_page():
    # 1..5, 7, 6, 8 : l'ensemble est complet mais la suite est désordonnée.
    _, spans = locate_parts(_numbered_pages({1: [1, 2, 3, 4, 5], 2: [7], 3: [6, 8]}))
    report = check_articles(spans, expected=8)
    assert any("hors ordre : 6 après 7" in line and "p. 3" in line for line in report)


def test_report_flags_article_numbers_outside_one_to_expected():
    _, spans = locate_parts(_numbered_pages({1: [0, 1, 2], 2: [3, 54]}))
    report = check_articles(spans, expected=3)
    assert any("inattendu : 0" in line and "p. 1" in line for line in report)
    assert any("inattendu : 54" in line and "p. 2" in line for line in report)


def test_report_is_not_empty_when_a_header_is_missing_and_a_reference_looks_like_one():
    # « Article 5 » absent ; le renvoi « Article 5 de la loi » en début de ligne dans
    # l'article 7 est pris pour un en-tête : la suite 1,2,3,4,6,7,5 doit être signalée.
    pages = _pages(
        "Article 1\na\nArticle 2\nb\nArticle 3\nc\nArticle 4\nd\n"
        "Article 6\ne\nArticle 7\nvoir\nArticle 5 de la loi\nf\n"
    )
    _, spans = locate_parts(pages)
    assert check_articles(spans, expected=7) != []


def test_page_without_trailing_newline_does_not_hide_header_at_top_of_next_page():
    pages = _pages("Vu\nArticle premier\nx", "Article 2\ny")
    text, spans = locate_parts(pages)
    assert _articles(spans) == [1, 2]
    assert spans[-1].page == 2
    _assert_full_coverage(text, spans)


def test_concatenate_returns_text_and_start_position_of_each_page():
    text, page_starts = concatenate(_pages("ab\n", "cd", "ef\n"))
    assert text == "ab\ncd\nef\n"
    assert page_starts == [(0, 1), (3, 2), (6, 3)]


def test_text_starting_with_article_one_has_no_empty_preamble_span():
    text, spans = locate_parts(_pages("Article premier\nx\nArticle 2\ny\n"))
    assert spans[0].article == 1 and spans[0].part == "dispositif"
    assert all(s.end > s.start for s in spans)
    _assert_full_coverage(text, spans)


def test_no_pages_gives_empty_text_and_no_span():
    assert locate_parts([]) == ("", [])
