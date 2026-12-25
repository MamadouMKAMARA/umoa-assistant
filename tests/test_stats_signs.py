"""Séries écrites en négatif ou dont le signe dépend d'une convention (audit du lot 2)."""
import pytest
from stats_base import COUNTRIES, YEARS, build

from src.stats.ask import ask

BOP = "milliards de FCFA"
# Importations toujours négatives : la grandeur croît du Bénin (10) au Togo (80).
IMPORTS = {("IMP", letter, year): -10.0 * (rank + 1) - (year - 2020)
           for rank, letter in enumerate(COUNTRIES) for year in YEARS}
SIGNED = {"IMP": ("Importations de biens (balance des paiements)", BOP),
          "INV": ("Investissement direct (balance des paiements)", BOP),
          "SOLDE": ("Solde budgétaire global", BOP)}


def answer(tmp_path, question):
    values = dict(IMPORTS)
    for rank, letter in enumerate(COUNTRIES):
        for year in YEARS:  # signe changeant : négatif au Bénin, positif ailleurs
            values["INV", letter, year] = values["SOLDE", letter, year] = float(rank * 10 - 5 + year - 2020)
    build(tmp_path, extra=SIGNED, values=values)
    return ask(question, None, tmp_path)["enveloppe"]


def test_the_highest_of_an_always_negative_series_is_the_largest_amount_with_the_source_sign(tmp_path):
    envelope = answer(tmp_path, "Importations de biens les plus élevées en 2022 ?")
    assert envelope["resultat"]["pays"] == ["Togo"]
    assert envelope["resultat"]["valeurs"] == [-82.0]
    assert "parmi les huit États" in envelope["texte"]
    assert "La source écrit cette série en négatif" in envelope["texte"]


def test_the_change_of_an_always_negative_series_is_the_change_of_the_amount(tmp_path):
    envelope = answer(tmp_path, "De combien les importations de biens du Togo ont-elles varié de 2020 à 2022 ?")
    assert envelope["resultat"]["valeurs"] == [2.0]  # de -80 à -82 : 2 de plus


def test_a_negative_value_of_a_series_that_changes_sign_is_given_with_the_convention_warning(tmp_path):
    envelope = answer(tmp_path, "Investissement direct du Bénin en 2022 ?")
    assert envelope["resultat"]["valeurs"] == [-3.0]
    assert ("Valeur négative dans la source : le sens dépend de la convention de la balance des paiements."
            in envelope["texte"])


@pytest.mark.parametrize("question", [
    "Quel pays avait l'investissement direct le plus élevé en 2022 ?",
    "Classement des pays selon l'investissement direct en 2022 ?",
    "De combien l'investissement direct du Bénin a-t-il varié de 2020 à 2022 ?",
    "En quelle année l'investissement direct du Togo était-il le plus faible entre 2020 et 2022 ?",
])
def test_no_ranking_extremum_or_change_on_a_series_whose_sign_is_a_convention(tmp_path, question):
    envelope = answer(tmp_path, question)
    assert envelope["refus"]["oui"]
    assert envelope["texte"] == ""


def test_the_refusal_says_that_the_series_changes_sign(tmp_path):
    envelope = answer(tmp_path, "Quel pays avait l'investissement direct le plus élevé en 2022 ?")
    assert envelope["refus"]["motif"] == "donnée absente"
    assert "change de signe dans la source" in envelope["verification"]["avertissements"][0]


def test_a_balance_that_changes_sign_is_still_ranked(tmp_path):
    envelope = answer(tmp_path, "Quel pays avait le solde budgétaire global le plus élevé en 2022 ?")
    assert envelope["resultat"]["pays"] == ["Togo"]
