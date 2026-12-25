"""Contrôle par les données : chaque attaque est une requête que SQLite exécute sans erreur."""
import sqlite3

import pytest

from src.stats.control import codes_used, control
from src.stats.execute import QueryRefused, run_query
from src.stats.link import link
from tests.stats_base import STATES, build, value


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return build(tmp_path_factory.mktemp("stats"))


def check(question, sql, base):
    result = run_query(base / "stats.sqlite", sql)
    return control(link(question, base), codes_used(sql), result, base)


def refused(question, sql, base, motif="requête incohérente"):
    with pytest.raises(QueryRefused) as error:
        check(question, sql, base)
    assert error.value.motif == motif, error.value.detail
    return error.value.detail


ONE = "Inflation au Mali en 2023 ?"
TOP = "Quel pays avait la plus forte inflation en 2023 ?"
THREE = "Quels sont les trois pays à la plus forte inflation en 2023 ?"
MEAN = "Quelle est la moyenne simple de l'inflation au Mali de 2021 à 2023 ?"
TOTAL = "Quelle est la somme des déposants du Mali et du Togo en 2023 ?"
FROM = "FROM stats WHERE code='INFA0'"


def test_accepts_the_value_of_the_question(base):
    checked = check(ONE, f"SELECT pays, annee, valeur {FROM} AND pays='Mali' AND annee=2023", base)
    assert checked.cells == [("Mali", 2023, 0, value("INFA0", "D", 2023))]
    assert checked.calcul is None


def test_accepts_the_union_when_the_question_names_no_country(base):
    checked = check("Inflation en 2023 ?", f"SELECT valeur {FROM} AND pays='UEMOA' AND annee=2023", base)
    assert checked.cells[0][0] == "UEMOA"


def test_accepts_a_ranking_over_the_eight_states_listed_by_name(base):
    states = ", ".join("'" + name.replace("'", "''") + "'" for name in STATES)
    checked = check(THREE, f"SELECT pays, valeur {FROM} AND pays IN ({states}) AND annee=2023 "
                           "ORDER BY valeur DESC LIMIT 3", base)
    assert [cell[0] for cell in checked.cells] == ["Togo", "Sénégal", "Niger"]


def test_recomputes_a_mean_a_sum_and_a_difference(base):
    mean = check(MEAN, f"SELECT AVG(valeur) AS valeur {FROM} AND pays='Mali' AND annee BETWEEN 2021 AND 2023", base)
    assert (mean.calcul, mean.total) == ("moyenne", value("INFA0", "D", 2022))
    total = check(TOTAL, "SELECT SUM(valeur) FROM stats WHERE code='DEP' AND pays IN ('Mali','Togo') "
                         "AND annee=2023", base)
    assert total.total == value("DEP", "D", 2023) + value("DEP", "T", 2023)
    change = check("De combien l'inflation au Mali a-t-elle varié entre 2021 et 2023 ?",
                   "SELECT MAX(CASE WHEN annee=2023 THEN valeur END) - MAX(CASE WHEN annee=2021 THEN valeur END) "
                   f"{FROM} AND pays='Mali' AND annee IN (2021,2023)", base)
    assert (change.calcul, change.total) == ("écart", 20)


ATTACKS = {
    "mauvais_mois": ("Inflation au Mali en juin 2023 ?",
                     "SELECT annee, mois, valeur FROM stats WHERE code='INFM0' AND pays='Mali' AND annee=2023 "
                     "AND mois=7"),
    "annee_differente": (ONE, f"SELECT valeur {FROM} AND pays='Mali' AND annee<>2023 LIMIT 1"),
    "annee_positive": (ONE, f"SELECT valeur {FROM} AND pays='Mali' AND annee>0 LIMIT 1"),
    "tri_inverse": (TOP, f"SELECT pays, valeur {FROM} AND pays<>'UEMOA' AND annee=2023 ORDER BY valeur ASC LIMIT 1"),
    "limit_sans_tri": (TOP, f"SELECT pays, valeur {FROM} AND pays<>'UEMOA' AND annee=2023 LIMIT 1"),
    "tri_sans_limit": (TOP, f"SELECT pays, valeur {FROM} AND pays<>'UEMOA' AND annee=2023 ORDER BY valeur DESC"),
    "valeur_multipliee": (ONE, f"SELECT valeur*10 AS valeur {FROM} AND pays='Mali' AND annee=2023"),
    "case_constante": (ONE, f"SELECT CASE WHEN annee=2023 THEN 999 ELSE valeur END {FROM} AND pays='Mali' "
                            "AND annee=2023"),
    "case_pays_renomme": (ONE, f"SELECT CASE pays WHEN 'Mali' THEN 'Togo' END AS pays, valeur {FROM} "
                               "AND pays='Mali' AND annee=2023"),
    "annee_en_valeur": (ONE, f"SELECT annee AS valeur {FROM} AND pays='Mali' AND annee=2023"),
    "arrondi_grossier": (ONE, f"SELECT ROUND(valeur, -3) {FROM} AND pays='Mali' AND annee=2023"),
    "comptage": (ONE, f"SELECT COUNT(valeur) {FROM} AND pays='Mali' AND annee=2023"),
    "classement_pays_manquant": (THREE, f"SELECT pays, valeur {FROM} AND pays NOT IN ('UEMOA','Togo') "
                                        "AND annee=2023 ORDER BY valeur DESC LIMIT 3"),
    "union_dans_un_classement": (THREE, f"SELECT pays, valeur {FROM} AND annee=2023 ORDER BY valeur DESC LIMIT 3"),
    "somme_avec_union": (TOTAL, "SELECT SUM(valeur) FROM stats WHERE code='DEP' AND pays IN ('Mali','Togo','UEMOA') "
                                "AND annee=2023"),
    "somme_gonflee_par_jointure": (TOTAL, "SELECT SUM(a.valeur) FROM stats a JOIN stats b ON a.code = b.code AND "
                                          "a.pays = b.pays WHERE a.code='DEP' AND a.pays IN ('Mali','Togo') "
                                          "AND a.annee=2023"),
    "pays_de_a_valeur_de_b": (ONE, "SELECT a.pays, b.valeur FROM stats a JOIN stats b ON a.annee = b.annee AND "
                                   "a.code = b.code WHERE a.code='INFA0' AND a.pays='Mali' AND b.pays='Togo' "
                                   "AND a.annee=2023"),
    "deux_codes_dans_une_moyenne": (MEAN, "SELECT AVG(valeur) FROM stats WHERE code IN ('INFA0','DEP') AND "
                                          "pays='Mali' AND annee BETWEEN 2021 AND 2023"),
    "serie_hors_candidats": (ONE, "SELECT valeur FROM stats WHERE code='DEP' AND pays='Mali' AND annee=2023"),
    "mauvais_pays": (ONE, f"SELECT 'Mali' AS pays, valeur {FROM} AND pays='Togo' AND annee=2023"),
}


@pytest.mark.parametrize("question, sql", ATTACKS.values(), ids=ATTACKS)
def test_refuses_a_query_whose_numbers_do_not_answer_the_question(base, question, sql):
    refused(question, sql, base)


def test_refuses_an_absolute_value_of_a_negative_number(tmp_path):
    build(tmp_path)
    with sqlite3.connect(tmp_path / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET valeur = -valeur WHERE code='INFA0' AND pays='Mali' AND annee=2023")
    refused(ONE, f"SELECT ABS(valeur) {FROM} AND pays='Mali' AND annee=2023", tmp_path)


def test_a_mean_over_incomplete_years_is_missing_data(tmp_path):
    build(tmp_path, skip=[("INFA0", "D", 2022)])
    detail = refused(MEAN, f"SELECT AVG(valeur) {FROM} AND pays='Mali' AND annee BETWEEN 2021 AND 2023",
                     tmp_path, "donnée absente")
    assert "Mali 2022" in detail
    assert "2020-2021, 2023-2024" in detail  # les périodes disponibles


def test_a_ranking_with_a_country_without_value_is_missing_data_with_the_reason(tmp_path):
    build(tmp_path, reasons={("INFA0", "T", 2023): "valeur fausse dans la source"})
    detail = refused(THREE, f"SELECT pays, valeur {FROM} AND pays<>'UEMOA' AND annee=2023 "
                            "ORDER BY valeur DESC LIMIT 3", tmp_path, "donnée absente")
    assert "Togo 2023" in detail and "valeur fausse dans la source" in detail


def test_refuses_a_tie_at_the_last_rank(tmp_path):
    build(tmp_path)
    with sqlite3.connect(tmp_path / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET valeur = 9999 WHERE code='INFA0' AND pays IN ('Togo','Mali') "
                           "AND annee=2023")
    detail = refused(TOP, f"SELECT pays, valeur {FROM} AND pays<>'UEMOA' AND annee=2023 ORDER BY valeur DESC LIMIT 1",
                     tmp_path)
    assert "ex aequo" in detail


@pytest.mark.parametrize("columns", ["'nombre' AS unite, valeur", "'autre' AS indicateur, valeur",
                                     "'PIBN' AS code, valeur"])
def test_refuses_a_row_that_names_another_unit_label_or_code(base, columns):
    refused(ONE, f"SELECT {columns} {FROM} AND pays='Mali' AND annee=2023", base)


def test_refuses_a_ranking_in_the_wrong_order(base):
    states = ", ".join("'" + name.replace("'", "''") + "'" for name in STATES)
    refused("Classez les pays selon l'inflation la plus forte en 2023.",
            f"SELECT pays, valeur {FROM} AND pays IN ({states}) AND annee=2023 ORDER BY valeur ASC LIMIT 8", base)


def test_refuses_a_difference_computed_with_the_years_reversed(base):
    refused("De combien l'inflation au Mali a-t-elle varié entre 2021 et 2023 ?",
            "SELECT MAX(CASE WHEN annee=2021 THEN valeur END) - MAX(CASE WHEN annee=2023 THEN valeur END) "
            f"{FROM} AND pays='Mali' AND annee IN (2021,2023)", base)


def test_checks_the_words_of_the_question_against_the_series_used(base):
    intent = link("Inflation au Mali en 2023 ?", base)
    intent.candidats = link("PIB du Mali en 2023 ?", base).candidats  # candidats trafiqués
    sql = "SELECT valeur FROM stats WHERE code='PIBN' AND pays='Mali' AND annee=2023"
    with pytest.raises(QueryRefused) as error:
        control(intent, codes_used(sql), run_query(base / "stats.sqlite", sql), base)
    assert error.value.motif == "question non comprise"


def test_a_decrease_between_two_years_stays_negative(tmp_path):
    build(tmp_path)
    with sqlite3.connect(tmp_path / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET valeur = 1 WHERE code='INFA0' AND pays='Mali' AND annee=2023")
    checked = check("De combien l'inflation au Mali a-t-elle varié entre 2021 et 2023 ?",
                    "SELECT MAX(CASE WHEN annee=2023 THEN valeur END) - MAX(CASE WHEN annee=2021 THEN valeur END) "
                    f"{FROM} AND pays='Mali' AND annee IN (2021,2023)", tmp_path)
    assert checked.total == 1 - value("INFA0", "D", 2021)
