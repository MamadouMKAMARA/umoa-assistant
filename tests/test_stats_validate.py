import csv
import re
from pathlib import Path

import pytest

from src.stats.execute import run_query
from src.stats.validate import validate
from test_stats_execute import ATTACKS, doubled_string

CODES = {"X1", "X2"}
OK = "SELECT pays, annee, valeur FROM stats WHERE code='X1' AND annee=2022"


def refused(sql):
    violations = validate(sql, allowed_codes=CODES)
    assert violations, f"requête acceptée à tort : {sql}"
    return violations


def check(sql, level, advice):
    """La requête est refusée à ce niveau, et le message dit quoi écrire à la place."""
    violations = refused(sql)
    assert {violation.niveau for violation in violations} == {level}
    assert any(advice in violation.message for violation in violations), violations


PARSE = {
    "syntax_error": ("SELEC valeur FROM", "SELECT"),
    "two_statements": (OK + "; DELETE FROM stats", "une seule"),
    "too_deeply_nested": (OK + " AND annee=" + "(" * 3000 + "1" + ")" * 3000, "simplifie"),
}


@pytest.mark.parametrize("sql, advice", PARSE.values(), ids=PARSE)
def test_refuses_at_parse_level(sql, advice):
    check(sql, "parse", advice)


def test_accepts_a_filtered_query():
    assert validate(OK, allowed_codes=CODES) == []


W = " WHERE code='X1' AND annee=2022"
POLICY = {
    "write": ("DELETE FROM stats", "SELECT"),
    "union": (OK + " UNION " + OK, "SELECT"),
    "function": ("SELECT load_extension(valeur) FROM stats" + W, "ROUND"),
    "like": ("SELECT valeur FROM stats WHERE code LIKE 'X%' AND annee=2022", "code = '…'"),
    "comment": (OK + " -- note", "commentaire"),
    "recursive_cte": ("WITH RECURSIVE r(n) AS (SELECT 1) SELECT n FROM r", "RECURSIVE"),
    "comma_join": ("SELECT a.valeur FROM stats a, stats b", "ON"),
    "join_on_constant": ("SELECT a.valeur FROM stats a JOIN stats b ON 1=1", "ON"),
    "scalar_max_with_constant": ("SELECT MAX(valeur, 1000) FROM stats" + W, "ROUND"),
}


@pytest.mark.parametrize("sql, advice", POLICY.values(), ids=POLICY)
def test_refuses_at_policy_level(sql, advice):
    check(sql, "politique", advice)


CATALOGUE = {
    "other_table": ("SELECT valeur FROM observation" + W, "FROM stats"),
    "sqlite_master": ("SELECT name FROM sqlite_master", "FROM stats"),
    "other_database": ("SELECT valeur FROM other.stats" + W, "FROM stats"),
    "unknown_column": ("SELECT montant FROM stats" + W, "pays, code, indicateur, annee, mois, valeur, unite"),
    "double_quoted_text": (OK + ' AND pays="Mali"', "apostrophes"),
    "cte_named_stats": ("WITH stats AS (SELECT 99 AS valeur) SELECT valeur FROM stats", "autre nom"),
    "constants_only": ("SELECT 99 AS valeur", "FROM stats"),
}


@pytest.mark.parametrize("sql, advice", CATALOGUE.values(), ids=CATALOGUE)
def test_refuses_at_catalogue_level(sql, advice):
    check(sql, "catalogue", advice)


FROM = "SELECT valeur FROM stats WHERE "
JOIN = "SELECT a.valeur FROM stats a JOIN stats b ON a.pays = b.pays WHERE "
INDICATOR = {
    "no_code": (FROM + "annee=2022", "code = '…'"),
    "no_year": (FROM + "code='X1'", "annee ="),
    "unknown_code": (FROM + "code='ZZ' AND annee=2022", "X1, X2"),
    "unknown_code_in_list": (FROM + "code IN ('X1','ZZ') AND annee=2022", "X1, X2"),
    "unknown_code_in_case": ("SELECT MAX(CASE WHEN code='ZZ' THEN valeur END) FROM stats" + W, "X1, X2"),
    "code_compared_by_range": (FROM + "code='X1' AND code > 'A' AND annee=2022", "code = '…'"),
    "filter_escaped_by_or": (FROM + "code='X1' AND annee=2022 OR pays='Mali'", "code = '…'"),
    "year_not_compared_to_a_number": (FROM + "code='X1' AND annee=annee", "annee ="),
    "one_side_of_self_join_without_code": (JOIN + "a.code='X1' AND a.annee=2022", "code = '…'"),
    "cte_without_filter": ("WITH t AS (SELECT valeur FROM stats) SELECT valeur FROM t" + "", "code = '…'"),
    "table_hidden_in_parentheses": ("SELECT valeur FROM (stats)" + W, "FROM stats"),
}


@pytest.mark.parametrize("sql, advice", INDICATOR.values(), ids=INDICATOR)
def test_refuses_at_indicator_level(sql, advice):
    check(sql, "indicateur", advice)


LEGITIMATE = {
    "code_list": FROM + "code IN ('X1','X2') AND annee BETWEEN 2020 AND 2022",
    "parentheses": "SELECT valeur FROM stats WHERE (code='X1' AND annee=2022)",
    "self_join": JOIN + "a.code='X1' AND b.code='X2' AND a.annee=2022 AND b.annee=a.annee",
    "cte": "WITH t AS (SELECT valeur FROM stats" + W + ") SELECT valeur FROM t",
}


@pytest.mark.parametrize("sql", LEGITIMATE.values(), ids=LEGITIMATE)
def test_accepts_legitimate_shapes(sql):
    assert validate(sql, allowed_codes=CODES) == []


SHAPE = {
    "times_constant": ("SELECT valeur*10 FROM stats", "sans calcul"),
    "plus_constant": ("SELECT valeur+1 FROM stats", "sans calcul"),
    "arithmetic_in_case": ("SELECT CASE WHEN annee=2022 THEN valeur/100 END FROM stats", "sans calcul"),
    "gap_of_two_columns": ("SELECT valeur - annee FROM stats", "MAX(CASE"),
    "constant_column": ("SELECT 999 FROM stats", "constante"),
    "constant_next_to_value": ("SELECT valeur, 999 AS total FROM stats", "constante"),
    "negated_value": ("SELECT -valeur FROM stats", "ROUND"),
    "negated_value_in_case": ("SELECT CASE WHEN annee=2022 THEN -valeur END FROM stats", "ROUND"),
    "concatenation": ("SELECT valeur || '0' FROM stats", "ROUND"),
}
SHAPE_OK = {
    "rounded_average": "SELECT pays, ROUND(AVG(valeur), 2) AS valeur, COUNT(*), ABS(MIN(valeur)) FROM stats",
    "gap_of_aggregates": "SELECT ROUND(MAX(valeur) - MIN(valeur), 1) FROM stats",
    "constant_in_case": "SELECT SUM(CASE WHEN annee=2022 THEN 1 ELSE 0 END) FROM stats",
}


@pytest.mark.parametrize("sql, advice", SHAPE.values(), ids=SHAPE)
def test_refuses_altered_value(sql, advice):
    check(sql + W, "indicateur", advice)


@pytest.mark.parametrize("sql", SHAPE_OK.values(), ids=SHAPE_OK)
def test_accepts_allowed_value_shapes(sql):
    assert validate(sql + W, allowed_codes=CODES) == []


NEGATION = {
    "year_different": (OK + " AND annee<>2023", "pays"),
    "code_not_in": (OK + " AND code NOT IN ('X2')", "pays"),
    "value_different": (OK + " AND valeur != 0", "pays"),
    "not_equality": (OK + " AND NOT (mois=0)", "pays"),
}


@pytest.mark.parametrize("sql, advice", NEGATION.values(), ids=NEGATION)
def test_refuses_negation_outside_country(sql, advice):
    check(sql, "politique", advice)


@pytest.mark.parametrize("condition", ["pays<>'UEMOA'", "pays NOT IN ('UEMOA','Mali')",
                                       "valeur IS NOT NULL"])
def test_accepts_negation_on_country_or_missing_value(condition):
    assert validate(f"{OK} AND {condition}", allowed_codes=CODES) == []


ROOT = Path(__file__).resolve().parents[1]
STATS_DB = ROOT / "corpus" / "stats" / "stats.sqlite"
with (ROOT / "eval" / "questions_chiffres.csv").open(encoding="utf-8", newline="") as handle:
    REFERENCES = {row["id"]: row["sql_reference"] for row in csv.DictReader(handle) if row["sql_reference"]}


@pytest.mark.skipif(not STATS_DB.exists(), reason="corpus/stats/stats.sqlite absent")
@pytest.mark.parametrize("sql", REFERENCES.values(), ids=REFERENCES)
def test_reference_query_passes_both_layers(sql):
    codes = set(re.findall(r"code='([^']+)'", sql))
    assert validate(sql, allowed_codes=codes) == []
    assert run_query(STATS_DB, sql).rows


def test_fifty_one_reference_queries_are_covered():
    assert len(REFERENCES) == 51


SEEN_BY_BOTH = {**ATTACKS, "doubled_string": doubled_string(18),
                "cartesian_product": "SELECT COUNT(*) FROM stats a, stats b, stats c"}


@pytest.mark.parametrize("sql", SEEN_BY_BOTH.values(), ids=SEEN_BY_BOTH)
def test_validator_alone_refuses_every_attack(sql):
    refused(sql)


@pytest.mark.parametrize("condition, advice", [
    ("annee='2023'", "annee = 2023, sans apostrophes"),
    ("annee IN (2022,'2023')", "annee = 2023, sans apostrophes"),
    ("annee BETWEEN '2021' AND 2022", "annee = 2021, sans apostrophes"),
    ("annee=2022 AND mois='6'", "mois = 6, sans apostrophes"),
])
def test_refuses_a_year_or_month_written_as_text(condition, advice):
    check(f"SELECT valeur FROM stats WHERE code='X1' AND {condition}", "indicateur", advice)


@pytest.mark.parametrize("sql", [
    "SELECT annee, valeur FROM stats WHERE code='X1' AND (annee=2021 OR annee=2023)",
    "SELECT a.valeur - b.valeur AS valeur FROM stats a JOIN stats b ON a.pays = b.pays "
    "WHERE a.code='X1' AND b.code='X1' AND a.annee=2023 AND b.annee=2021",
], ids=["years_joined_by_or", "gap_between_two_years_of_the_same_code"])
def test_no_longer_refuses_a_legitimate_query(sql):
    assert validate(sql, allowed_codes=CODES) == []


def test_still_refuses_a_gap_between_two_different_codes():
    check("SELECT a.valeur - b.valeur FROM stats a JOIN stats b ON a.pays = b.pays "
          "WHERE a.code='X1' AND b.code='X2' AND a.annee=2023", "indicateur", "MAX(CASE")


def test_refuses_year_alternatives_that_leave_a_way_out():
    check("SELECT valeur FROM stats WHERE code='X1' AND (annee=2021 OR pays='Mali')", "indicateur", "annee =")


def test_a_left_join_condition_does_not_count_as_a_filter_on_the_left_table():
    check("SELECT a.valeur FROM stats a LEFT JOIN stats b ON a.pays = b.pays AND a.code='X1' "
          "WHERE b.code='X2' AND a.annee=2022", "indicateur", "absent pour a")
