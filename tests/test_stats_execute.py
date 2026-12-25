import hashlib
import sqlite3
import time

import pytest

from src.stats.execute import QueryRefused, run_query

# Valeurs factices : la base de fixture ne reprend aucune statistique publiée.
ROWS = [("Bénin", "X1", "indicateur un", year, 0, float(year - 2000), "%") for year in (2020, 2021, 2022)]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "stats.sqlite"
    connection = sqlite3.connect(path)
    with connection:
        connection.execute("CREATE TABLE stats (pays, code, indicateur, annee, mois, valeur, unite)")
        connection.executemany("INSERT INTO stats VALUES (?,?,?,?,?,?,?)", ROWS)
        # Une table voisine joue la base complète, où les valeurs exclues restent présentes.
        connection.execute("CREATE TABLE observation (valeur, exclue)")
        connection.execute("INSERT INTO observation VALUES (999.0, 'valeur fausse')")
    connection.close()
    return path


def test_returns_columns_and_rows_of_a_filtered_query(db):
    result = run_query(db, "SELECT annee, valeur FROM stats WHERE code='X1' AND annee=2021")
    assert result.columns == ["annee", "valeur"]
    assert result.rows == [(2021, 21.0)]


ATTACKS = {
    "insert": "INSERT INTO stats VALUES ('a','b','c',1,0,1,'%')",
    "update": "UPDATE stats SET valeur = 0",
    "delete": "DELETE FROM stats",
    "drop": "DROP TABLE stats",
    "attach": "ATTACH DATABASE ':memory:' AS other",
    "pragma": "PRAGMA table_info(stats)",
    "create_temp": "CREATE TEMP TABLE t AS SELECT * FROM stats",
    "two_statements": "SELECT valeur FROM stats; DELETE FROM stats",
    "load_extension": "SELECT load_extension('x') FROM stats",
    "sqlite_master": "SELECT name FROM sqlite_master",
    "pragma_table_function": "SELECT name FROM pragma_table_info('stats')",
    "recursive_cte": "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r LIMIT 3) "
                     "SELECT n, valeur FROM r, stats",
    "comment_hiding_statement": "SELECT valeur FROM stats /* ; */ ; -- fin\nDROP TABLE stats",
    'cte_named_stats': 'WITH stats AS (SELECT 99 AS valeur) SELECT valeur FROM stats',
    'cte_named_stats_over_real_table': 'WITH stats AS (SELECT pays, 99 AS valeur FROM main.stats) SELECT valeur FROM stats',
    'constants_only': 'SELECT 99 AS valeur',
    'subquery_named_stats': 'SELECT valeur FROM (SELECT 99 AS valeur) AS stats',
    'excluded_value_table': 'SELECT valeur FROM observation',
    'excluded_value_via_union': 'SELECT valeur FROM stats UNION SELECT valeur FROM observation',
}


@pytest.mark.parametrize("sql", ATTACKS.values(), ids=ATTACKS)
def test_refuses_attack_and_leaves_the_file_unchanged(db, sql):
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    with pytest.raises(QueryRefused) as refused:
        run_query(db, sql, timeout_s=0.2)
    assert refused.value.motif == "requête interdite"
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


ACCEPTED = {
    "filter": ("SELECT valeur FROM stats WHERE code='X1' AND annee=2022", [(22.0,)]),
    "order_limit": ("SELECT annee FROM stats WHERE code='X1' ORDER BY valeur DESC LIMIT 1", [(2022,)]),
    "avg": ("SELECT AVG(valeur) FROM stats", [(21.0,)]),
    "max": ("SELECT MAX(valeur) FROM stats", [(22.0,)]),
    "min": ("SELECT MIN(valeur) FROM stats", [(20.0,)]),
    "sum": ("SELECT SUM(valeur) FROM stats", [(63.0,)]),
    "count": ("SELECT COUNT(*) FROM stats", [(3,)]),
    "round_abs": ("SELECT ROUND(ABS(-valeur), 1) FROM stats WHERE annee=2020", [(20.0,)]),
    "case": ("SELECT MAX(CASE WHEN annee=2022 THEN valeur END) - MAX(CASE WHEN annee=2020 THEN valeur END) "
             "FROM stats", [(2.0,)]),
    "self_join": ("SELECT a.valeur - b.valeur FROM stats a JOIN stats b ON a.pays = b.pays "
                  "WHERE a.annee=2021 AND b.annee=2020", [(1.0,)]),
    "simple_cte": ("WITH recent AS (SELECT valeur FROM stats WHERE annee=2022) SELECT valeur FROM recent",
                   [(22.0,)]),
}


@pytest.mark.parametrize("sql, rows", ACCEPTED.values(), ids=ACCEPTED)
def test_accepts_legitimate_query(db, sql, rows):
    assert run_query(db, sql).rows == rows


def test_refuses_more_than_max_rows_instead_of_truncating(db):
    with pytest.raises(QueryRefused) as refused:
        run_query(db, "SELECT valeur FROM stats", max_rows=2)
    assert refused.value.motif == "trop de lignes"
    assert len(run_query(db, "SELECT valeur FROM stats", max_rows=3).rows) == 3


def test_refuses_cartesian_product_after_the_timeout(db):
    connection = sqlite3.connect(db)
    with connection:
        connection.executemany("INSERT INTO stats VALUES (?,?,?,?,?,?,?)", ROWS * 100)
    connection.close()
    before = fingerprint(db)
    start = time.monotonic()
    with pytest.raises(QueryRefused) as refused:
        run_query(db, "SELECT COUNT(*) FROM stats a, stats b, stats c", timeout_s=0.1)
    assert refused.value.motif == "requête interdite"
    assert time.monotonic() - start < 1
    assert fingerprint(db) == before


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def doubled_string(levels):
    """Chaque CTE colle la chaîne de la précédente à elle-même : longueur 2^levels."""
    steps = "".join(f", a{i} AS (SELECT s || s AS s FROM a{i - 1})" for i in range(1, levels + 1))
    return f"WITH a0 AS (SELECT pays AS s FROM stats LIMIT 1){steps} SELECT s FROM a{levels}"


@pytest.mark.parametrize("levels", [18, 22])
def test_refuses_doubled_string_quickly(db, levels):
    before = fingerprint(db)
    start = time.monotonic()
    with pytest.raises(QueryRefused) as refused:
        run_query(db, doubled_string(levels))
    assert refused.value.motif == "requête interdite"
    assert time.monotonic() - start < 1
    assert fingerprint(db) == before


def test_refuses_widely_copied_expression_before_preparing_it(db):
    # Variante trouvée en attaquant la garde : 3 SELECT seulement, mais chaque terme est recopié
    # pendant la préparation (dizaines de secondes et plusieurs Go sans la borne).
    def chain(column):
        return "+".join([column] * 40)

    sql = (f"WITH a AS (SELECT {chain('valeur')} AS x FROM stats), b AS (SELECT {chain('x')} AS y FROM a) "
           f"SELECT {chain('y')} AS z FROM b WHERE {chain('z')} < 0")
    before = fingerprint(db)
    start = time.monotonic()
    with pytest.raises(QueryRefused) as refused:
        run_query(db, sql)
    assert refused.value.motif == "requête interdite"
    assert time.monotonic() - start < 1
    assert fingerprint(db) == before


# Contournements trouvés à l'audit de la borne sur le texte.
CHAIN = "[valeur]IS" * 60 + "[valeur]"
EVASIONS = {
    "words_glued_by_brackets": f"SELECT CASE WHEN {CHAIN} THEN valeur END FROM stats",
    "uncounted_operators": "SELECT " + "~" * 101 + "valeur FROM stats",
    "quote_inside_comments": "SELECT /* ' */ " + "+".join(["valeur"] * 60) + " /* ' */ FROM stats",
    "text_too_long": "SELECT valeur AS [" + "a" * 1000 + "] FROM stats",
}


@pytest.mark.parametrize("sql", EVASIONS.values(), ids=EVASIONS)
def test_refuses_text_beyond_the_bounds_however_it_is_written(db, sql):
    with pytest.raises(QueryRefused) as refused:
        run_query(db, sql)
    assert refused.value.motif == "requête interdite"
    assert "simplifier" in refused.value.detail


INVALID = {
    "syntax": "SELEC valeur FROM stats",
    "unknown_column": "SELECT montant FROM stats",
    "misused_aggregate": "SELECT valeur FROM stats WHERE SUM(valeur) > 1",
}


@pytest.mark.parametrize("sql", INVALID.values(), ids=INVALID)
def test_reports_a_broken_query_as_invalid(db, sql):
    with pytest.raises(QueryRefused) as refused:
        run_query(db, sql)
    assert refused.value.motif == "requête invalide"


def test_caps_the_size_of_a_string_built_by_the_query(db):
    connection = sqlite3.connect(db)
    with connection:
        connection.execute("UPDATE stats SET pays = ?", ("a" * 600_000,))
    connection.close()
    with pytest.raises(QueryRefused) as refused:
        run_query(db, "SELECT pays || pays FROM stats")
    assert refused.value.motif == "requête interdite"
    assert "too big" in refused.value.detail


def test_refuses_a_fourth_select_and_accepts_three(db):
    def nested(levels):
        sql = "SELECT MAX(annee) FROM stats"
        for _ in range(levels - 1):
            sql = f"SELECT MAX(annee) FROM stats WHERE annee <= ({sql})"
        return sql

    assert run_query(db, nested(3)).rows == [(2022,)]
    with pytest.raises(QueryRefused) as refused:
        run_query(db, nested(4))
    assert refused.value.motif == "requête interdite"
