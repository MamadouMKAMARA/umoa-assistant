import pytest

from src.stats.link import link, periods_for
from tests.stats_base import STATES, build


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return build(tmp_path_factory.mktemp("stats"))


@pytest.mark.parametrize("question, countries", [
    ("Inflation ivoirienne en 2023 ?", ["Côte d'Ivoire"]),
    ("Inflation au Burkina en 2023 ?", ["Burkina Faso"]),
    ("Inflation en Guinée-Bissau en 2023 ?", ["Guinée-Bissau"]),
    ("Inflation au Niger et au Mali en 2023 ?", ["Niger", "Mali"]),
    ("Inflation dans la zone UEMOA en 2023 ?", ["UEMOA"]),
    ("Inflation de l'Union en 2023 ?", ["UEMOA"]),
])
def test_reads_countries_from_names_demonyms_and_variants(base, question, countries):
    assert link(question, base).pays == countries


def test_a_question_without_country_is_about_the_union(base):
    assert link("Quelle a été l'inflation en 2023 ?", base).pays == ["UEMOA"]


@pytest.mark.parametrize("question", [
    "Quel pays avait la plus forte inflation en 2023 ?",
    "Quels sont les trois pays de l'UEMOA au PIB le plus élevé en 2023 ?",
])
def test_asking_which_country_covers_the_eight_states_without_the_union(base, question):
    assert link(question, base).pays == STATES


@pytest.mark.parametrize("question", [
    "Quelle était l'inflation au Ghana en 2023 ?",
    "Inflation nigériane en 2023 ?",
    "PIB de la Guinée en 2023 ?",
])
def test_a_country_outside_the_union_is_out_of_scope(base, question):
    assert link(question, base).refus == "hors périmètre"


@pytest.mark.parametrize("question", [
    "Quel était le cours du cedi ghanéen en 2023 ?",
    "Quel était le cours du franc guinéen en 2023 ?",
])
def test_an_outside_word_naming_a_covered_currency_is_not_refused(base, question):
    assert link(question, base).pays == ["UEMOA"]


def periods(question, base):
    return link(question, base).periodes


@pytest.mark.parametrize("question, expected", [
    ("Inflation au Mali en 2023 ?", [(2023, 0)]),
    ("Inflation au Mali en 2021 et 2023 ?", [(2021, 0), (2023, 0)]),
    ("PIB du Togo de 2021 à 2024 ?", [(2021, 0), (2022, 0), (2023, 0), (2024, 0)]),
    ("Déposants au Togo entre 2021 et 2023 ?", [(2021, 0), (2022, 0), (2023, 0)]),
    ("De combien le PIB du Togo a-t-il augmenté entre 2021 et 2023 ?", [(2021, 0), (2023, 0)]),
    ("Inflation au Niger en juin 2024 ?", [(2024, 6)]),
    ("Inflation au Niger de janvier à mars 2024 ?", [(2024, 1), (2024, 2), (2024, 3)]),
    ("PIB à prix constants base 2008 du Togo en 2023 ?", [(2023, 0)]),
])
def test_reads_years_ranges_bounds_and_months(base, question, expected):
    assert periods(question, base) == expected


@pytest.mark.parametrize("question, expected", [
    ("PIB du Togo depuis 2022 ?", [(2022, 0), (2023, 0), (2024, 0)]),
    ("Dernière année disponible du PIB du Togo ?", [(2024, 0)]),
])
def test_resolves_open_periods_with_the_years_of_the_series(base, question, expected):
    intent = link(question, base)
    assert periods_for(intent, "PIBN", base) == expected


@pytest.mark.parametrize("question, operation, n, sens", [
    ("Inflation au Mali en 2023 ?", "valeur", 0, ""),
    ("Quel a été le taux d'inflation moyen au Mali en 2023 ?", "valeur", 0, ""),
    ("PIB du Togo de 2021 à 2023 ?", "liste", 0, ""),
    ("L'inflation a-t-elle été plus forte au Mali ou au Togo en 2023 ?", "extremum", 1, "desc"),
    ("Entre le Mali et le Togo, qui avait le PIB le plus faible en 2023 ?", "extremum", 1, "asc"),
    ("Quels sont les trois pays au PIB le plus élevé en 2023 ?", "classement", 3, "desc"),
    ("Quelle est la moyenne simple de l'inflation au Mali de 2021 à 2023 ?", "moyenne", 0, ""),
    ("Quel est le PIB cumulé du Mali et du Togo en 2023 ?", "somme", 0, ""),
    ("De combien le PIB du Togo a-t-il augmenté entre 2021 et 2023 ?", "ecart", 0, ""),
    ("Quel écart de PIB entre le Mali et le Togo en 2023 ?", "ecart", 0, ""),
])
def test_reads_the_requested_operation(base, question, operation, n, sens):
    intent = link(question, base)
    assert (intent.operation, intent.n, intent.sens) == (operation, n, sens)


def codes(question, base):
    return [candidate.code for candidate in link(question, base).candidats]


def test_proposes_the_series_whose_label_matches_the_question(base):
    intent = link("Combien de déposants avait la microfinance au Togo en 2023 ?", base)
    best = intent.candidats[0]
    assert (best.code, best.unite, best.annees) == ("DEP", "nombre", (2020, 2024))


def test_expands_the_question_with_the_versioned_synonyms(tmp_path):
    build(tmp_path, synonyms=[("épargnants", "déposants")])
    assert codes("Nombre d'épargnants au Togo en 2023 ?", tmp_path) == ["DEP"]


def test_a_consumption_function_is_proposed_only_when_named(base):
    assert "INFALIM" not in codes("Inflation au Mali en 2023 ?", base)
    assert codes("Inflation de l'alimentation au Mali en 2023 ?", base)[0] == "INFALIM"


def test_a_named_month_selects_monthly_series_and_a_year_alone_annual_ones(base):
    assert codes("Inflation au Mali en juin 2023 ?", base) == ["INFM0"]
    assert "INFM0" not in codes("Inflation au Mali en 2023 ?", base)


def test_no_matching_series_is_out_of_scope(base):
    assert link("Quelle heure est-il à Bamako ?", base).refus == "hors périmètre"


def test_the_policy_rate_is_not_loaded_and_is_out_of_scope(base):
    assert link("Quel était le taux directeur en 2023 ?", base).refus == "hors périmètre"


def test_a_calculation_the_code_cannot_redo_is_not_understood(base):
    intent = link("Quel est le taux de variation du PIB du Togo entre 2021 et 2023 ?", base)
    assert intent.refus == "question non comprise" and "variation" in intent.non_compris


def test_gdp_is_nominal_unless_constant_prices_are_named(base):
    assert codes("PIB du Togo en 2023 ?", base) == ["PIBN"]
    assert codes("PIB à prix constants du Togo en 2023 ?", base) == ["PIBC"]


@pytest.mark.parametrize("verb", ["s'élève", "s'élevait", "s'est élevé"])
def test_reads_how_much_something_amounts_to(base, verb):
    assert link(f"À combien {verb} le PIB du Togo en 2023 ?", base).refus is None


def test_ranks_the_states_on_the_latest_available_year(base):
    intent = link("Quel pays avait la plus forte inflation la dernière année disponible ?", base)
    assert (intent.refus, intent.operation, intent.derniere) == (None, "extremum", True)
