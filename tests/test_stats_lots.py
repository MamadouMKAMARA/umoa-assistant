"""Lot 2 (ticket 10) : 561 séries, et les questions du lot 1 ne changent pas de série. Vrais libellés."""
import pytest

from src.stats.ask import ask
from src.stats.download import STATS_DIR
from src.stats.link import link
from src.stats.match import series

pytestmark = pytest.mark.skipif(not (STATS_DIR / "stats.sqlite").exists(), reason="stats.sqlite absent")


def codes(question):
    intent = link(question, STATS_DIR)
    return [] if intent.refus else [c.code for c in intent.candidats]


@pytest.mark.parametrize("question, code", [
    ("Dépenses de l'État du Mali en 2014 ?", "FP1023A0AP"),
    ("Solde budgétaire du Mali en 2014 ?", "FP1043A0AP"),
    ("Solde global du Mali en 2014 ?", "FP1043A0AP"),
    ("Importations de biens et services du Mali en 2014 ?", "SR1024A0BP"),
    ("Dépôts au Mali en 2014 ?", "SF4027A0AP"),
    ("Balance courante du Mali en 2014 ?", "SE1400A0AP"),
    ("Taux de couverture au Mali en 2014 ?", "SF1583A0AP"),
])
def test_a_series_of_the_first_batch_keeps_priority_at_equal_coverage(question, code):
    assert codes(question)[0] == code


def test_a_series_of_the_second_batch_named_in_full_is_still_chosen():
    assert codes("Dépenses totales de l'État du Mali en 2014 ?")[0] == "FP1024A0AP"


def test_a_balance_that_adds_the_capital_account_must_be_named():
    assert codes("Balance courante du Mali en 2014 ?")[0] == "SE1400A0AP"
    assert "SE1447A0AP" not in codes("Solde des transactions courantes du Mali en 2014 ?")
    assert codes("Solde des comptes des transactions courantes et de capital du Mali en 2014 ?")[0] == "SE1447A0AP"


@pytest.mark.parametrize("question, unwanted", [
    # « dont X », « branche X », « X terme », « hors UEMOA » : des détails, à nommer pour les obtenir
    ("Exportations de biens du Mali en 2014 ?", "SE1405A0AP"),
    ("Importations de biens du Mali en 2014 ?", "SE1495A0AP"),
    ("Crédits à court terme au Mali en 2014 ?", "SF2261A0AP"),
    ("Taux d'intérêt moyen des crédits au Mali en juin 2024 ?", "SF2117M0AP"),
    ("Taux moyen de rémunération des dépôts au Mali en juin 2024 ?", "SF2139M0AP"),
])
def test_a_detail_series_is_never_offered_without_being_named(question, unwanted):
    assert unwanted not in codes(question)


@pytest.mark.parametrize("question, code", [
    ("Exportations d'or du Mali en 2014 ?", "SE1405A0AP"),
    ("Crédits à court terme au Mali en 2014 ?", "SF2303A0AP"),
    ("Crédits à court terme à la branche pêche au Mali en 2014 ?", "SF2261A0AP"),
    ("Stock d'actifs financiers du Mali en 2018 ?", "SE2000A0AP"),
])
def test_the_named_detail_and_the_total_are_found(question, code):
    assert codes(question)[0] == code


@pytest.mark.parametrize("question", [
    "Crédits des banques à la branche pêche au Mali en 2014 ?",  # trois termes possibles
    "Stock des investissements directs au Mali en 2018 ?",  # actifs ou passifs
])
def test_a_real_ambiguity_is_refused(question):
    assert codes(question) == []


def test_a_monthly_bank_rate_says_so_next_to_the_annual_one():
    intent = link("Taux d'intérêt moyen des crédits accordés par les banques au Mali en juin 2024 ?", STATS_DIR)
    assert intent.candidats[0].code == "SF2100M0AP" and intent.candidats[0].libelle.endswith(", mensuel")


def test_a_word_found_only_inside_a_parenthesis_does_not_name_a_series():
    # « de base » n'est pas « (base engagements) » : le solde global n'est pas le solde de base.
    assert codes("Solde de base du Mali en 2023 ?")[0] == "FP1097A0AP"
    assert codes("Solde budgétaire global avec dons, base engagements, du Mali en 2023 ?")[0] == "FP1043A0AP"


@pytest.mark.parametrize("question", ["Importations de services du Mali en 2023 ?",
                                      "Exportations de services du Mali en 2023 ?"])
def test_services_alone_are_not_goods_and_services_and_the_closest_series_are_named(question):
    intent = link(question, STATS_DIR)
    assert intent.refus == "question non comprise"
    assert "services" in intent.raisons[0].split("Séries proches :")[1]


def test_goods_and_services_named_together_are_still_found():
    assert codes("Importations de biens et services du Mali en 2023 ?")[0] == "SR1024A0BP"
    assert codes("Achats à l'étranger du Mali en 2023 ?")[0] == "SR1024A0BP"


@pytest.mark.parametrize("question", [
    "Importations de produits pétroliers les plus élevées en 2022",
    "Quel pays avait les importations de produits pétroliers les plus élevées en 2022 ?"])
def test_the_largest_oil_imports_of_2022_are_those_of_cote_d_ivoire(question):
    envelope = ask(question, None, STATS_DIR)["enveloppe"]
    assert envelope["resultat"]["pays"] == ["Côte d'Ivoire"]
    assert "La source écrit cette série en négatif" in envelope["texte"]


def test_a_qualifier_written_inside_a_parenthesis_still_names_its_series():
    assert codes("Taux de bancarisation strict des adultes au Togo en 2024 ?")[0] == "SF4003A0AP"


def test_the_service_debits_written_as_negative_are_ranked_on_their_amount():
    """« Balance des services - Débit » : un débit, toujours négatif, pas un solde."""
    signs = {s.code: s.signe for s in series(STATS_DIR)}
    assert signs["SE1431A0AP"] == signs["SE1432A0AP"] == "negatif"
    assert signs["SE1428A0AP"] == ""  # la balance des services elle-même est un solde
