"""Tests du nettoyage des pages (`src/ingest/cleaning.py`, ticket 06) : fixtures minuscules."""
import pytest

from src.ingest.cleaning import clean_pages


def page(n, text):
    return {"page": n, "text": text}


def clean_text(text, n=2, rules=("page_numbers",)):
    return clean_pages([page(n, text)], list(rules))[0]["text"]


# Point 1
@pytest.mark.parametrize("line", ["7", "137", " 12 ", "- 12 -", "–45–", "— 3"])
def test_a_line_made_only_of_a_one_to_three_digit_number_is_removed_anywhere_on_the_page(line):
    assert clean_text(f"avant\n{line}\naprès\n") == "avant\naprès\n"
    assert clean_text(f"{line}\nsuite\n") == "suite\n"
    assert clean_text(f"fin\n{line}") == "fin\n"  # dernière ligne sans « \n »


# Point 2
@pytest.mark.parametrize("line", ["1.", "12.", "1 O.", "a)", "(2)", "59 ;"])
def test_definition_numbers_and_list_markers_are_kept(line):
    text = f"avant\n{line}\naprès\n"
    assert clean_text(text) == text


# Point 3
LETTERHEAD = (
    "Avenue Abdoulaye FADIGA\n"
    "BP 3108 -Dakar- Sênégal\n"
    "\n"
    "Tel.: (221) 33 839 05 00 /Fax: (221) 33 823 93 35\n"
    "c9urrier.bçeao@bçeao.int I www.bcca9.int\n"
)


def test_letterhead_is_removed_from_the_first_line_to_the_www_line_on_page_one():
    text = f"Article premier. - Objet\nx\n{LETTERHEAD}Article 2. - Champ\n"
    assert clean_text(text, n=1, rules=("letterhead",)) == (
        "Article premier. - Objet\nx\nArticle 2. - Champ\n"
    )


def test_letterhead_is_left_alone_on_a_page_other_than_the_first_of_the_text():
    text = f"x\n{LETTERHEAD}y\n"
    assert clean_text(text, n=2, rules=("letterhead",)) == text


def test_letterhead_without_a_www_line_in_the_six_following_lines_removes_nothing():
    text = "Avenue Abdoulaye FADIGA\n" + "ligne\n" * 6 + "www.bceao.int\n"
    assert clean_text(text, n=1, rules=("letterhead",)) == text


# Point 4
def test_cleaned_pages_keep_their_numbers_and_order_and_do_not_modify_the_input():
    pages = [page(1, "a\n3\n"), page(2, "b\n"), page(3, "4\nc")]
    before = [dict(p) for p in pages]
    result = clean_pages(pages, ["page_numbers", "letterhead"])
    assert [p["page"] for p in result] == [1, 2, 3]
    assert [p["text"] for p in result] == ["a\n", "b\n", "c"]
    assert pages == before


def test_other_page_fields_are_carried_over():
    pages = [{"texte_id": "T", "page": 1, "text": "5\nx\n", "ocr": True}]
    assert clean_pages(pages, ["page_numbers"]) == [
        {"texte_id": "T", "page": 1, "text": "x\n", "ocr": True}
    ]


# Point 5 (module)
def test_no_rule_returns_identical_pages():
    pages = [page(1, "a\n3\n" + LETTERHEAD)]
    assert clean_pages(pages, []) == pages


def test_unknown_rule_is_refused():
    with pytest.raises(ValueError, match="inconnue"):
        clean_pages([page(1, "a")], ["nope"])
