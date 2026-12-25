"""Routeur (phase 5, ticket 01) : règles de choix du module, base factice, aucun modèle."""
import sqlite3

import pytest

from src.router.route import route
from tests.stats_base import build

SYNONYMS = [("vie chère", "taux d'inflation"), ("croissance", "taux de croissance réel du PIB")]


@pytest.fixture
def base(tmp_path):
    return build(tmp_path, synonyms=SYNONYMS)


def test_badly_worded_figure_question_still_goes_to_figures(base):
    found = route("L'inflation galopante des ménages au Mali en 2023, ça donne quoi ?", base)
    assert found.modules == "chiffres"
    assert found.parties == {"chiffres": "L'inflation galopante des ménages au Mali en 2023, ça donne quoi ?"}
    assert any("inflation" in reason for reason in found.raisons)


@pytest.mark.parametrize("question", [
    "À partir de quel montant un bureau de change doit-il identifier son client ?",
    "Au Mali, une banque doit-elle vérifier l'identité d'un client ?",
    "Quelle amende risque une banque qui ne déclare pas une opération suspecte ?",
])
def test_rule_question_goes_to_texts_even_with_an_amount_or_a_country(base, question):
    found = route(question, base)
    assert found.modules == "textes" and found.parties == {"textes": question}
    assert any(reason.startswith("textes :") for reason in found.raisons)


@pytest.mark.parametrize("question", [
    "Quel est le taux d'inflation ?",
    "Quel pays a la plus forte croissance ?",
    "Combien de chômeurs au Sénégal ?",
    "Le chômage au Niger en 2022 ?",
    "La vie chère au Togo ?",
])
def test_statistical_turn_or_synonym_goes_to_figures_without_a_full_match(base, question):
    assert route(question, base).modules == "chiffres"


@pytest.mark.parametrize("question", [
    "Qu'en est-il de l'argent ?",
    "Les Fintech sont-elles dans le champ de la réglementation de l'UMOA ?",
    "Parlez-moi des dépôts en espèces.",
])
def test_doubt_goes_to_texts_and_says_so(base, question):
    found = route(question, base)
    assert found.modules == "textes" and found.raisons


@pytest.mark.parametrize("question", [
    "Comment préparer un gâteau au chocolat ?",
    "Quel temps fera-t-il demain à Dakar ?",
])
def test_off_topic_question_calls_no_module(base, question):
    found = route(question, base)
    assert found.modules == "aucun" and found.parties == {}
    assert any("hors périmètre" in reason for reason in found.raisons)


def test_mixed_question_is_cut_at_the_conjunction_one_signal_per_part(base):
    found = route("Combien de déposants de la microfinance au Mali en 2022, et quelle amende risque "
                  "une banque qui ne déclare pas une opération suspecte ?", base)
    assert found.modules == "mixte"
    assert found.parties == {
        "chiffres": "Combien de déposants de la microfinance au Mali en 2022",
        "textes": "Quelle amende risque une banque qui ne déclare pas une opération suspecte ?"}


def test_part_that_refers_back_to_the_other_receives_the_whole_question(base):
    question = ("Combien de déposants de la microfinance au Mali en 2022, et que faut-il vérifier "
                "pour en ouvrir un ?")
    assert route(question, base).parties == {
        "chiffres": "Combien de déposants de la microfinance au Mali en 2022", "textes": question}


@pytest.mark.parametrize("question", [
    "Combien de déposants au Mali en 2022 une banque doit-elle déclarer ?",
    "Le PIB du Mali en 2022 et le délai de déclaration d'une opération suspecte ?",
])
def test_without_a_clean_cut_texts_get_the_whole_question_and_figures_nothing(base, question):
    found = route(question, base)
    assert found.modules == "mixte" and found.parties == {"chiffres": None, "textes": question}


def test_rule_with_a_country_and_a_year_but_no_indicator_stays_with_texts(base):
    assert route("Une banque au Mali peut-elle refuser un mineur en 2024 ?", base).modules == "textes"


def test_tool_words_are_not_read_as_indicator_words(base):
    # « donne » (mot outil) se réduit comme « dons » (libellé) par la règle de singulier.
    with sqlite3.connect(base / "stats.sqlite") as connection:
        connection.execute("INSERT INTO stats VALUES ('Mali', 'DONS', 'Recettes et dons', 2021, 0, 0.5, '%')")
    found = route("Donne-moi le chômage au Bénin en 2021.", base)
    assert found.modules == "chiffres" and not any("donne" in reason for reason in found.raisons)


@pytest.mark.parametrize("question", [
    "Quel est le taux d'inflation au Mali et quelle amende risque une banque ?",
    "Parlez-moi de l'inflation et quelle sanction risque une banque ?",
    "Donnez l'inflation du Mali puis dites quelle amende risque une banque ?",
    "Au Mali, une banque doit-elle vérifier les déposants de la microfinance ?",
])
def test_recognised_indicator_with_a_rule_is_always_mixed(base, question):
    assert route(question, base).modules == "mixte"


def test_linking_words_of_the_labels_are_not_indicator_words(base):
    with sqlite3.connect(base / "stats.sqlite") as connection:
        connection.execute("INSERT INTO stats VALUES ('Mali', 'X', 'Solde avec dons et sur base plus large', "
                           "2021, 0, 0.5, '%')")
    found = route("Et avec plus de soin, sur place au Mali en 2021, que doit faire une banque ?", base)
    assert found.modules == "textes"


def test_piece_without_a_clear_signal_goes_to_texts_even_if_it_names_a_country(base):
    found = route("Quel est le PIB du Mali en 2022 ? Et la situation au Togo ?", base)
    assert found.modules == "mixte"
    assert found.parties == {"chiffres": "Quel est le PIB du Mali en 2022 ?", "textes": "La situation au Togo ?"}


def test_middle_piece_without_signal_goes_to_texts(base):
    found = route("Le PIB du Mali en 2022 ; parlez-moi aussi du reste ; et quelle sanction ?", base)
    assert found.parties == {"chiffres": "Le PIB du Mali en 2022",
                             "textes": "Parlez-moi aussi du reste ; Quelle sanction ?"}


@pytest.mark.parametrize("question, sent", [
    ("Pour mon mémoire : quel est le PIB du Mali en 2022 ?", "Quel est le PIB du Mali en 2022 ?"),
    ("Au Mali : quel est le PIB en 2022 ?", "Au Mali : quel est le PIB en 2022 ?"),
])
def test_introduction_before_a_colon_is_removed_only_if_it_asks_nothing(base, question, sent):
    assert route(question, base).parties == {"chiffres": sent}


@pytest.mark.parametrize("question, figures", [
    ("Au Mali, quelle amende risque une banque, et combien de déposants comptait la microfinance en 2022 ?",
     "Combien de déposants comptait la microfinance en 2022 au Mali ?"),
    ("Nous travaillons au Togo. Quelle amende risque une banque ? Combien de déposants en 2022 ?",
     "Combien de déposants en 2022 au Togo ?"),
    ("Quelle amende risque une banque en juin 2024, et quel est le taux d'inflation au Niger ?",
     "Quel est le taux d'inflation au Niger en juin 2024 ?"),
])
def test_piece_receives_the_only_country_and_date_of_the_question(base, question, figures):
    found = route(question, base)
    assert found.parties["chiffres"] == figures
    assert any("repris de la question" in reason for reason in found.raisons)


@pytest.mark.parametrize("question, missing", [
    ("Au Mali et au Togo, quelle amende risque une banque, et combien de déposants en 2022 ?", "le pays"),
    ("Quelle amende risquait une banque en 2021 ou en 2023, et quel est le PIB du Mali ?", "l'année"),
])
def test_several_countries_or_years_are_never_guessed(base, question, missing):
    found = route(question, base)
    assert found.parties["chiffres"] is None and found.blocage == f"précisez {missing}"


def test_year_of_a_cited_text_and_ranking_of_countries_receive_nothing(base):
    found = route("Que dit l'instruction de 2017 sur le Mali, et quel pays a le plus de déposants ?", base)
    assert found.parties["chiffres"] == "Quel pays a le plus de déposants ?"


@pytest.mark.parametrize("texts", [
    "Combien de temps faut-il les garder ?",
    "Que doit-on vérifier pour les ouvrir ?",
    "Quelle sanction risquent ces institutions ?",
])
def test_pronoun_without_antecedent_sends_the_whole_question_to_texts(base, texts):
    question = f"Combien de déposants au Mali en 2022, et {texts[0].lower()}{texts[1:]}"
    assert route(question, base).parties["textes"] == question


@pytest.mark.parametrize("question", [
    "Quel montant peut-on payer au Togo en 2022 ?",
    "Quel est le plafond au Togo en 2022 ?",
    "Quel est le montant maximum au Mali en 2022 ?",
    "Parlez-moi des papiers.",
    "Et le liquide ?",
])
def test_ceiling_permission_and_everyday_words_of_the_domain_go_to_texts(base, question):
    assert route(question, base).modules == "textes"


def test_asking_to_know_a_figure_is_not_a_rule(base):
    assert route("Peut-on connaître le PIB du Mali en 2022 ?", base).modules == "chiffres"


@pytest.mark.parametrize("label, question", [
    ("Montant des dépôts", "Une banque doit-elle accepter un dépôt en espèces ?"),
    ("Fonds propres", "Une banque doit-elle vérifier l'origine des fonds ?"),
    ("Actifs extérieurs", "Une banque doit-elle geler les actifs d'un client ?"),
    ("Degré d'ouverture", "Une banque doit-elle différer l'ouverture d'un compte ?"),
])
def test_everyday_words_of_the_texts_are_not_indicators_on_their_own(base, label, question):
    with sqlite3.connect(base / "stats.sqlite") as connection:
        connection.execute("INSERT INTO stats VALUES ('Mali', 'X', ?, 2021, 0, 0.5, '%')", (label,))
    assert route(question, base).modules == "textes"
