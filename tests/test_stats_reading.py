"""Constats d'audit (D-060), lus sur les vrais libellés et synonymes ; aucune valeur n'est vérifiée ici."""
import pytest

from src.stats.ask import ask
from src.stats.download import STATS_DIR
from src.stats.link import STATES, link

pytestmark = pytest.mark.skipif(not (STATS_DIR / "stats.sqlite").exists(), reason="stats.sqlite absent")

GDP, GDP_CONSTANT = "SR1015A0BP", "SR1015A0BQ"


def read(question):
    return link(question, STATS_DIR)


@pytest.mark.parametrize("question, sens", [
    ("Quel pays a eu le taux de croissance réel du PIB le plus bas en 2023 ?", "asc"),
    ("Quel pays avait le PIB nominal le moins élevé en 2023 ?", "asc"),
    ("Quel pays avait le déficit budgétaire le plus élevé en 2023 ?", "asc"),
    ("Quel pays avait le déficit budgétaire le plus faible en 2023 ?", "desc"),
])
def test_reads_the_direction_of_a_superlative_and_of_a_deficit(question, sens):
    intent = read(question)
    assert (intent.refus, intent.operation, intent.sens) == (None, "extremum", sens)


def test_the_answer_says_how_a_deficit_was_read():
    text = ask("Quel pays avait le déficit budgétaire le plus élevé en 2023 ?", None)["enveloppe"]["texte"]
    assert "Déficit lu comme un solde négatif" in text


@pytest.mark.parametrize("question", [
    "Quel est le pays au PIB nominal le plus élevé en 2023 ?",
    "Quels sont les pays au PIB nominal le plus élevé en 2023 ?",
])
def test_asking_which_country_never_answers_with_the_union(question):
    intent = read(question)
    assert intent.refus is None and intent.pays == STATES


@pytest.mark.parametrize("question, periods", [
    ("PIB nominal du Mali 2015-2020 ?", [(y, 0) for y in range(2015, 2021)]),
    ("En juin, quel était le taux d'inflation au Niger en 2023 ?", [(2023, 6)]),
    ("Taux d'inflation au Niger fin juin 2023 ?", [(2023, 6)]),
    ("Taux d'inflation au Niger en juin 2022 et juin 2023 ?", [(2022, 6), (2023, 6)]),
    ("PIB nominal du Mali de 2023 à 2021 ?", [(2021, 0), (2022, 0), (2023, 0)]),
])
def test_reads_the_whole_period(question, periods):
    intent = read(question)
    assert (intent.refus, intent.periodes) == (None, periods)


@pytest.mark.parametrize("question, word", [
    ("Taux d'inflation au Niger depuis janvier 2023 ?", "depuis"),
    ("Taux d'inflation au Niger en juin 2022 et 2023 ?", "2023"),
    ("PIB nominal du Mali avant 2020 ?", "avant"),
    ("PIB nominal du Mali après 2020 ?", "apres"),
    ("Quel est le taux de chômage au Bénin en 2023 ?", "chomage"),
    ("PIB nominal de tous les pays sauf le Mali en 2023 ?", "sauf"),
    ("PIB nominal de l'UEMOA hors Côte d'Ivoire en 2023 ?", "hors"),
    ("Recettes totales hors dons de l'UEMOA hors Côte d'Ivoire en 2023 ?", "hors"),
    ("Taux d'inflation en Allemagne en 2023 ?", "allemagne"),
    ("Taux d'inflation à Madagascar en 2023 ?", "madagascar"),
    ("Taux d'inflation à Dakar en 2023 ?", "dakar"),
    ("Quels sont le PIB nominal et le taux d'inflation du Mali en 2023 ?", "inflation"),
    ("PIB nominal par habitant du Mali en 2023 ?", "habitant"),
    ("PIB nominal du Mali en dollars en 2023 ?", "dollars"),
    ("Part de l'UEMOA dans le PIB nominal du Mali en 2023 ?", "part"),
    ("Exportations de biens du Mali vers le Sénégal en 2023 ?", "vers"),
    ("Le taux d'inflation du Mali a-t-il dépassé 5 % en 2023 ?", "depasse"),
    ("Quel pays a eu la plus forte baisse de l'inflation en 2023 ?", "baisse"),
    ("Cours de l'euro en 2023 ?", "euro"),
    ("Quel pays avait le deuxième PIB nominal le plus élevé en 2023 ?", "deuxieme"),
    ("Quel est le taux de variation du PIB nominal du Togo entre 2021 et 2023 ?", "variation"),
])
def test_refuses_and_names_the_word_it_does_not_understand(question, word):
    trace = ask(question, lambda prompt: pytest.fail("le modèle ne doit pas être appelé"))
    envelope = trace["enveloppe"]
    assert envelope["refus"]["motif"] == "question non comprise", envelope
    assert word in trace["lecture"]["non_compris"]
    assert envelope["resultat"] is None and envelope["texte"] == ""


def test_the_refusal_proposes_three_series_without_a_figure():
    envelope = ask("PIB nominal par habitant du Mali en 2023 ?", None)["enveloppe"]
    detail = envelope["verification"]["avertissements"][0]
    assert "« habitant »" in detail and detail.count("\n- ") == 3


def test_gdp_means_nominal_gdp_and_says_that_constant_prices_exist():
    envelope = ask("Quel est le PIB du Mali en 2023 ?", None)["enveloppe"]
    assert envelope["resultat"]["code"] == GDP
    assert "à prix constants" in envelope["texte"].split("Source :")[1]


@pytest.mark.parametrize("code", [GDP_CONSTANT, "SR1040A0BP", "FP1092A0AP"])
def test_refuses_a_model_that_picks_another_series_than_the_one_asked(code):
    sql = f"SELECT pays, annee, valeur FROM stats WHERE code='{code}' AND pays='Mali' AND annee=2023"
    envelope = ask("Quel est le PIB nominal du Mali en 2023 ?", lambda prompt: sql)["enveloppe"]
    assert envelope["refus"]["oui"] and envelope["resultat"] is None


@pytest.mark.parametrize("question", [
    "Inflation cumulée du Mali de 2021 à 2023 ?",
    "Somme des taux d'inflation du Mali et du Togo en 2023 ?",
])
def test_never_adds_up_rates(question):
    envelope = ask(question, None)["enveloppe"]
    assert envelope["refus"]["motif"] == "question non comprise"
    assert "n'additionne pas" in envelope["verification"]["avertissements"][0]


def test_says_that_no_country_was_named():
    text = ask("Quel est le taux d'inflation en 2023 ?", None)["enveloppe"]["texte"]
    assert "Aucun pays nommé : valeur de l'Union (UEMOA)." in text


def test_a_count_is_written_with_what_it_counts_and_table_titles_are_the_source_s():
    text = ask("Combien de déposants comptait la microfinance au Togo en 2022 ?", None)["enveloppe"]["texte"]
    assert "déposants." in text and "(nombre)" not in text
    assert "(titre de la source)" in text


def test_an_extremum_over_years_of_one_country_does_not_say_among_one_country():
    text = ask("Quel a été le PIB nominal le plus élevé du Mali de 2021 à 2023 ?", None)["enveloppe"]["texte"]
    assert "parmi Mali" not in text and "Mali, 2023" in text


@pytest.mark.parametrize("verb", ["Compare", "Comparez", "Comparer"])
def test_compare_introduces_a_list_of_countries(verb):
    both = read("PIB nominal du Mali et du Togo en 2023 ?")
    compared = read(f"{verb} le PIB nominal du Mali et du Togo en 2023.")
    assert (compared.refus, compared.pays, compared.periodes, compared.operation) == (
        None, both.pays, both.periodes, both.operation)
    assert compared.candidats[0].code == GDP


def test_compare_introduces_a_list_of_periods():
    intent = read("Compare le PIB nominal du Mali en 2021 et 2023.")
    assert (intent.refus, intent.periodes, intent.operation) == (None, [(2021, 0), (2023, 0)], "liste")


@pytest.mark.parametrize("question, word", [
    ("Compare le PIB nominal du Mali en 2023.", "compare"),  # rien à comparer
    ("Compare le PIB nominal du Mali et du Togo en 2021 et 2023, sauf le Niger.", "sauf"),
])
def test_compare_keeps_the_same_checks(question, word):
    intent = read(question)
    assert intent.refus and word in intent.non_compris


def test_compare_two_places_that_are_not_a_list_is_refused():
    assert read("Compare le PIB nominal du Mali au Togo en 2023.").refus == "question non comprise"


@pytest.mark.parametrize("question, code", [
    ("Indice des prix à la consommation au Mali en 2022 ?", "SR3017A0BP"),
    ("Quel était l'indice des prix de l'alimentation au Mali en 2022 ?", "SR3021A0BP"),
    ("Les prix à la consommation au Mali en 2022 ?", "SR3072A0BP"),  # sans « indice » : l'inflation
])
def test_asking_for_the_price_index_never_answers_with_inflation(question, code):
    intent = read(question)
    assert intent.refus is None and intent.candidats[0].code == code


@pytest.mark.parametrize("question, operation", [
    ("En moyenne, quel a été le taux d'inflation au Mali entre 2020 et 2022 ?", "moyenne"),
    ("Montrez le PIB nominal du Mali année par année, de 2021 à 2023.", "liste"),
    ("À combien se sont élevées les recettes fiscales du Mali en 2014 ?", "valeur"),
    ("Affichez le PIB nominal du Mali sur 2021-2023.", "liste"),
    ("Quel montant de produit net bancaire les banques du Mali ont-elles en 2019 ?", "valeur"),
])
def test_reads_common_ways_of_asking(question, operation):
    intent = read(question)
    assert (intent.refus, intent.operation) == (None, operation)


@pytest.mark.parametrize("question, code", [
    ("Combien le Mali a-t-il exporté d'or en 2022 ?", "SE1405A0AP"),
    ("Intérêts sur la dette publique du Mali en 2022 ?", "FP1030A0AP"),
    ("Crédits à court terme aux bâtiments et travaux publics au Mali en 2022 ?", "SF2280A0AP"),
    ("Crédits à court terme déclarés à la centrale des risques au Mali en 2022 ?", "SF2303A0AP"),
    ("À quel taux les dépôts à terme étaient-ils rémunérés au Togo en juin 2025 ?", "SF2137M0AP"),
])
def test_reads_the_usual_words_of_the_domain(question, code):
    intent = read(question)
    assert intent.refus is None and intent.candidats[0].code == code
