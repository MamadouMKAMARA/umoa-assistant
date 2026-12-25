"""Routeur avec les séries du lot 2 : seuls le lot 1 et les synonymes nomment un indicateur."""
import csv

import pytest

from src.retrieval.index import ROOT
from src.router.route import route
from src.stats.download import STATS_DIR

pytestmark = pytest.mark.skipif(not (STATS_DIR / "stats.sqlite").exists(), reason="stats.sqlite absent")


def questions(name):
    with (ROOT / "eval" / name).open(encoding="utf-8", newline="") as handle:
        return {row["id"]: row["question"] for row in csv.DictReader(handle)}


def test_the_head_word_of_a_second_batch_label_does_not_open_the_figures_module():
    assert route(questions("questions.csv")["Q010"], STATS_DIR).modules == "textes"


def test_memoire_is_not_an_indicator():
    assert route("Que doit contenir le mémoire adressé à la banque ?", STATS_DIR).modules == "textes"


def test_a_rule_word_that_belongs_to_the_name_of_a_series_is_not_a_rule():
    assert route(questions("questions_chiffres.csv")["S028"], STATS_DIR).modules == "chiffres"


def test_every_numeric_question_of_the_sixty_goes_to_the_figures_module():
    """Restent aux textes ou hors périmètre : deux questions de règle et le chômage."""
    other = {i for i, q in questions("questions_chiffres.csv").items() if route(q, STATS_DIR).modules != "chiffres"}
    assert other == {"S020", "S059", "S060"}
