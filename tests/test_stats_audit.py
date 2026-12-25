"""Constats de l'audit à froid (tickets 08 et 09) : zéro réponse à côté. Base factice."""
import json
import sqlite3

import pytest

from src.stats.ask import ask, main
from tests.stats_base import build, value


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return build(tmp_path_factory.mktemp("stats"))


def answer(question, directory):
    return ask(question, None, directory)["enveloppe"]


def refused(question, directory, motif="question non comprise"):
    envelope = answer(question, directory)
    assert envelope["refus"] == {"oui": True, "motif": motif}, envelope
    assert envelope["resultat"] is None and envelope["lignes"] == []
    return envelope


def answered(question, directory):
    envelope = answer(question, directory)
    assert not envelope["refus"]["oui"], envelope["verification"]
    return envelope["resultat"]


@pytest.mark.parametrize("question", [
    "Quelle inflation plus élevée que l'UEMOA au Mali en 2023 ?",
    "Le Mali a-t-il plus d'inflation que le Togo en 2023 ?",
    "Un PIB plus élevé que le Mali au Togo en 2023 ?",
])
def test_a_comparison_with_que_is_refused(base, question):
    assert "« que »" in refused(question, base)["verification"]["avertissements"][0]


@pytest.mark.parametrize("question", [
    "Est-ce que l'inflation au Mali était la plus forte en 2021 et 2023 ?",
    "Que valait l'inflation au Mali en 2023 ?",
    "Qu'est-ce que l'inflation la plus élevée du Mali de 2021 à 2023 ?",
])
def test_que_is_still_accepted_in_a_question_form(base, question):
    answered(question, base)


@pytest.mark.parametrize("question", [
    "Inflation au Mali en 2020 et au Togo en 2022 ?",
    "En 2020 au Mali et en 2022 au Togo, quelle inflation ?",
])
def test_crossed_requests_are_refused(base, question):
    refused(question, base)


def test_a_linking_word_is_never_explained_by_a_label(tmp_path):
    build(tmp_path)
    with sqlite3.connect(tmp_path / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET indicateur = 'Nombre de déposants et clients sur la microfinance' "
                           "WHERE code = 'DEP'")
    for word in ("et", "sur", "par", "sans", "ou"):
        refused(f"Déposants {word} microfinance au Mali en 2023 ?", tmp_path)


@pytest.mark.parametrize("question", [
    "Inflation du Mali au Togo en 2023 ?",
    "Inflation du Togo de la Côte d'Ivoire en 2023 ?",
    "Déposants du Sénégal au Mali en 2023 ?",
    "Inflation du Mali dans la zone UEMOA en 2023 ?",
    "Taux d'inflation en moyenne annuelle, indice global : Mali au Togo, 2023",
    "Inflation : Mali : Togo, 2023",
])
def test_two_places_that_are_not_a_list_are_refused(base, question):
    refused(question, base)


@pytest.mark.parametrize("question", [
    "Inflation au Mali et au Togo en 2023 ?",
    "Inflation du Mali, du Togo et du Niger en 2023 ?",
    "L'inflation a-t-elle été plus forte au Mali ou au Togo en 2023 ?",
    "Entre le Mali et le Togo, quelle inflation la plus forte en 2023 ?",
    "Taux d'inflation en moyenne annuelle, indice global : Mali et Togo, 2023",
])
def test_places_listed_with_and_or_comma_are_accepted(base, question):
    answered(question, base)


def balances(directory, negative=()):
    """Deux soldes (global et de base) et la dette ; `negative` : pays dont les soldes sont négatifs."""
    build(directory, synonyms=[("déficit", "solde budgétaire global avec dons")])
    labels = {"PIBN": "Solde budgétaire de base", "PIBC": "Solde budgétaire global avec dons (base engagements)"}
    with sqlite3.connect(directory / "stats.sqlite") as connection:
        for code, label in labels.items():
            connection.execute("UPDATE stats SET indicateur = ? WHERE code = ?", (label, code))
        for country in negative:
            connection.execute("UPDATE stats SET valeur = -valeur WHERE pays = ? AND code IN ('PIBN', 'PIBC')",
                               (country,))
    return directory


def test_the_global_balance_comes_first_and_the_answer_names_the_other_reading(tmp_path):
    envelope = answer("Solde budgétaire du Mali en 2023 ?", balances(tmp_path))
    assert envelope["resultat"]["code"] == "PIBC"
    assert "Autre lecture possible : « Solde budgétaire de base »" in envelope["texte"]


def test_a_model_picking_the_other_series_is_also_reported(tmp_path):
    sql = "SELECT pays, annee, valeur FROM stats WHERE code='PIBN' AND pays='Mali' AND annee=2023"
    envelope = ask("Solde budgétaire du Mali en 2023 ?", lambda prompt: sql, balances(tmp_path))["enveloppe"]
    assert "Autre lecture possible : « Solde budgétaire global avec dons" in envelope["texte"]


def test_no_other_reading_when_the_label_is_fully_asked(tmp_path):
    envelope = answer("Solde budgétaire de base du Mali en 2023 ?", balances(tmp_path))
    assert envelope["resultat"]["code"] == "PIBN"
    assert "Autre lecture possible" not in envelope["texte"]


def test_the_lowest_deficit_only_ranks_negative_balances(tmp_path):
    base = balances(tmp_path, negative=["Mali", "Togo"])
    result = answered("Quel pays avait le déficit budgétaire global le plus faible en 2023 ?", base)
    assert result["pays"] == ["Mali"]


def test_the_highest_surplus_only_ranks_positive_balances(tmp_path):
    base = balances(tmp_path, negative=["Togo", "Sénégal"])
    result = answered("Quel pays avait le solde budgétaire global excédent le plus élevé en 2023 ?", base)
    assert result["pays"] == ["Niger"]


@pytest.mark.parametrize("asked, side", [("excédent", "en excédent"), ("déficit", "en déficit")])
def test_a_ranking_by_sign_says_which_states_it_compares(tmp_path, asked, side):
    base = balances(tmp_path, negative=["Togo", "Sénégal"])
    text = answer(f"Quel pays avait le solde budgétaire global {asked} le plus élevé en 2023 ?", base)["texte"]
    assert f"parmi les huit États (seulement ceux {side})" in text


@pytest.mark.parametrize("question, negative, word", [
    ("Quel pays avait le déficit budgétaire global le plus élevé en 2023 ?", [], "aucun déficit"),
    ("Déficit budgétaire global du Mali en 2023 ?", [], "aucun déficit"),
    ("Solde budgétaire global excédent du Mali en 2023 ?", ["Mali"], "aucun excédent"),
])
def test_no_balance_of_the_asked_sign_is_a_missing_value(tmp_path, question, negative, word):
    envelope = refused(question, balances(tmp_path, negative), "donnée absente")
    assert word in envelope["verification"]["avertissements"][0]


def test_a_refusal_carries_no_value_and_keeps_the_rows_as_a_diagnostic(base):
    sql = "SELECT pays, annee, valeur FROM stats WHERE code='INFA0' AND pays='Mali' AND annee=2022"
    trace = ask("Inflation au Mali en 2023 ?", lambda prompt: sql, base)
    envelope = trace["enveloppe"]
    assert envelope["refus"]["motif"] == "requête incohérente"
    assert envelope["lignes"] == [] and envelope["resultat"] is None
    wrong = str(value("INFA0", "D", 2022))
    assert wrong not in str({k: v for k, v in trace.items() if k != "diagnostic"})
    assert trace["diagnostic"]["lignes"][0]["valeur"] == value("INFA0", "D", 2022)


def test_the_reason_of_an_excluded_value_is_given_without_figures(tmp_path):
    reason = "la source écrit 45 145 % (voisins : 5,0 %) : valeur non fiable (80,2 en 2015)"
    build(tmp_path, reasons={("INFA0", "D", 2023): reason})
    envelope = refused("Inflation au Mali en 2023 ?", tmp_path, "donnée absente")
    detail = envelope["verification"]["avertissements"][0]
    assert "valeur écartée : la source écrit" in detail
    assert not any(figure in detail for figure in ("45 145", "5,0", "80,2"))


def method(directory, code, kind, how):
    with sqlite3.connect(directory / "bceao.sqlite") as connection:
        connection.execute("UPDATE indicateur SET type_serie = ?, methode = ? WHERE code = ?", (kind, how, code))


@pytest.mark.parametrize("unit, kind, how", [
    ("milliards de FCFA", "Stock", "Fin de periode"),
    ("millions de FCFA", "Ratio", "Moyenne ponderee sur la periode"),
    ("FCFA pour une unité", "Stock", "Moyenne sur la periode"),
    ("points de pourcentage", "Flux", "Somme sur la periode"),
    ("points de service pour 10 000 adultes", "Ratio", "Nombre total"),
])
def test_never_adds_up_levels(tmp_path, unit, kind, how):
    build(tmp_path)
    with sqlite3.connect(tmp_path / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET unite = ? WHERE code = 'DEP'", (unit,))
    method(tmp_path, "DEP", kind, how)
    envelope = refused("Somme des déposants du Mali et du Togo en 2023 ?", tmp_path)
    assert "n'additionne pas" in envelope["verification"]["avertissements"][0]


def test_adds_up_flows(tmp_path):
    build(tmp_path)
    method(tmp_path, "DEP", "Flux", "Somme sur la periode")
    answered("Somme des déposants du Mali et du Togo en 2023 ?", tmp_path)


@pytest.mark.parametrize("question", [
    "Inflation au Mali en 2023 en FCFA ?",
    "PIB nominal du Mali en 2023 en dollars ?",
    "PIB nominal du Mali en euros en 2023 ?",
    "PIB nominal base 2008 du Mali en 2023 ?",
])
def test_refuses_a_unit_or_a_base_the_series_does_not_have(base, question):
    refused(question, base)


def test_a_foreign_currency_is_refused_even_when_the_label_names_it(tmp_path):
    build(tmp_path)
    with sqlite3.connect(tmp_path / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET indicateur = 'Cours du dollar US' WHERE code = 'DEP'")
    refused("Cours du dollar US en dollars en 2023 ?", tmp_path)


def test_accepts_base_2008_on_a_constant_price_series(base):
    answered("PIB à prix constants base 2008 du Mali en 2023 ?", base)


def test_the_unit_is_also_checked_in_the_label_form(base):
    refused("Taux d'inflation en moyenne annuelle, indice global : Mali, 2023, en FCFA", base)


@pytest.mark.parametrize("question", [
    "La vie chère au Mali sauf en 2023 ?",
    "La vie chère au Mali hors 2023 ?",
    "La vie chère au Mali avant 2023 ?",
    "La vie chère au Mali après 2023 ?",
    "La vie chère au Mali au premier semestre 2023 ?",
    "La vie chère au Mali au dernier trimestre 2023 ?",
    "La vie plus chère au Mali que prévu en 2023 ?",
    "La vie chère à Bamako en 2023 ?",
])
def test_no_proposal_when_the_question_cannot_be_carried_over(base, question):
    envelope = ask(question, None, base)["enveloppe"]
    assert envelope["refus"]["oui"] and envelope["propositions"] == [] and not envelope["proposable"]


UNCLEAR = "Les déposants fidèles au Mali en 2023 ?"


def test_the_screen_says_which_words_are_not_carried_over(base, tmp_path, capsys):
    main([UNCLEAR, "--no-llm"], stats_dir=base, trace_path=tmp_path / "t.jsonl")
    assert "Non repris : « fidèles »" in capsys.readouterr().out


def test_the_choice_uses_the_list_already_shown(base, tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    main([UNCLEAR, "--no-llm"], stats_dir=base, trace_path=path)
    first = json.loads(path.read_text(encoding="utf-8"))
    shown = "Nombre de déposants de la microfinance : Togo, 2021"  # la liste gardée fait foi
    first["enveloppe"]["propositions"][0]["question"] = shown
    path.write_text(json.dumps(first, ensure_ascii=False) + "\n", encoding="utf-8")
    capsys.readouterr()
    main([UNCLEAR, "--no-llm", "--choix", "1"], stats_dir=base, trace_path=path)
    assert f"Question choisie : {shown}" in capsys.readouterr().out
    last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert last["choix"] == {"question_initiale": UNCLEAR, "numero": 1, "trace_id_liste": first["trace_id"]}


def test_a_choice_without_a_previous_list_records_the_list_first(base, tmp_path):
    path = tmp_path / "t.jsonl"
    main([UNCLEAR, "--no-llm", "--choix", "1"], stats_dir=base, trace_path=path)
    shown, chosen = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert chosen["choix"]["trace_id_liste"] == shown["trace_id"]


@pytest.mark.parametrize("word", ["sans", "excepté", "avant", "après", "jusqu'en"])
def test_a_reversing_word_before_a_period_is_refused_even_when_a_label_holds_it(tmp_path, word):
    build(tmp_path)
    with sqlite3.connect(tmp_path / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET indicateur = 'Nombre de déposants sans avant après jusqu en excepté' "
                           "WHERE code = 'DEP'")
    refused(f"Nombre de déposants au Mali {word} 2023 ?", tmp_path)


def test_a_share_of_gdp_is_never_answered_with_an_amount(base):
    refused("PIB nominal du Mali en % du PIB en 2023 ?", base)


@pytest.mark.parametrize("question, word", [
    ("PIB nominal du Mali par an en 2023 ?", "an"),
    ("PIB nominal du Mali pas en 2023 ?", "pas"),
    ("PIB nominal des autres pays en 2023 ?", "autres"),
    ("PIB nominal par secteur du Mali en 2023 ?", "par"),
])
def test_words_that_change_the_request_are_not_tool_words(base, question, word):
    assert f"« {word} »" in refused(question, base)["verification"]["avertissements"][0]


def test_the_winning_year_of_a_maximum_is_the_only_period_of_the_result(base):
    result = answered("Quelle a été l'inflation la plus élevée au Mali de 2021 à 2023 ?", base)
    assert result["periodes"] == ["2023"]


def test_a_linking_word_inside_the_name_as_the_label_writes_it_is_read(tmp_path):
    build(tmp_path)
    with sqlite3.connect(tmp_path / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET indicateur = 'Nombre de déposants et clients sur la microfinance' "
                           "WHERE code = 'DEP'")
    answered("Déposants et clients sur la microfinance au Mali en 2023 ?", tmp_path)
