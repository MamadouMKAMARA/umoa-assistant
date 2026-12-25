"""Intégration du ticket 06 : le nettoyage sur le vrai corpus (sans Ollama).

Sautée si `corpus/processed/` est absent.
"""
import csv
import json
import re
from pathlib import Path

import pytest

from src.ingest.cleaning import CLEANING_RULES, clean_pages
from src.ingest.dispositions import structure_text

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus" / "processed"
IDS = [f"LBC-0{i}" for i in range(1, 7)]

pytestmark = pytest.mark.skipif(
    not all((CORPUS / i / "pages.jsonl").exists() for i in IDS), reason="corpus/processed absent"
)


def load(text_id):
    path = CORPUS / text_id / "pages.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def inventory_row(text_id):
    with open(ROOT / "corpus" / "inventaire.csv", encoding="utf-8", newline="") as f:
        return next(r for r in csv.DictReader(f) if r["id"] == text_id)


def counts(result):
    kinds = [d["unit_id"].split(":")[1].split("-")[0] for d in result.dispositions]
    return {k: kinds.count(k) for k in sorted(set(kinds))}, len(
        [d for d in result.dispositions if d.get("terme")]
    )


# Point 7
@pytest.mark.parametrize("text_id", IDS)
def test_cleaning_keeps_the_counts_of_articles_annexes_and_definitions_and_the_report_empty(text_id):
    pages = load(text_id)
    before = structure_text(pages, inventory_row(text_id))
    after = structure_text(clean_pages(pages, CLEANING_RULES), inventory_row(text_id))
    assert before.report == [] and after.report == []
    assert counts(after) == counts(before)


# Point 8
def test_first_article_of_lbc_03_no_longer_contains_the_letterhead():
    result = structure_text(clean_pages(load("LBC-03"), CLEANING_RULES), inventory_row("LBC-03"))
    first = next(d for d in result.dispositions if d["unit_id"] == "LBC-03:art-1")
    assert "FADIGA" not in first["texte"] and "bceao.int" not in first["texte"]


@pytest.mark.parametrize("text_id", ["LBC-03", "LBC-04", "LBC-05"])
def test_letterhead_is_gone_from_every_text_that_had_it(text_id):
    raw = "".join(p["text"] for p in load(text_id))
    cleaned = "".join(p["text"] for p in clean_pages(load(text_id), CLEANING_RULES))
    assert "FADIGA" in raw and "FADIGA" not in cleaned


@pytest.mark.parametrize("text_id", IDS)
def test_no_line_made_only_of_a_page_number_remains_in_any_text(text_id):
    lines = [
        line
        for p in clean_pages(load(text_id), CLEANING_RULES)
        for line in p["text"].splitlines()
    ]
    assert [x for x in lines if re.fullmatch(r"\s*[-–—]?\s*\d{1,3}\s*[-–—]?\s*", x)] == []
