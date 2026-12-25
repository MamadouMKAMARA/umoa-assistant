"""Le script de relecture des réponses attendues dans le HTML brut (ticket 05 de la phase 4)."""
import ast
import csv
import sqlite3
from pathlib import Path

import pytest

from scripts import verify_stats_questions as script

# Page factice à la forme d'EDEN : codes et valeurs inventés, sans rapport avec la source.
SERIES = {"KKKX1": ["10,000", "12,500", "-"], "DDDX1": ["1 000,000", "8,000", "9,000"],
          "ZZZX1": ["2 000,000", "99,000", "9,000"]}
NAMES = {"KKK": "Sénégal", "DDD": "Mali", "ZZZ": "UEMOA"}
FIELDS = ["id", "question", "type", "reponse_attendue", "tolerance", "entites", "sql_reference",
          "tableau", "code_source", "periode", "notes", "unite"]


def cells(tag, values):
    return "<tr>" + "".join(f'<{tag} class="x">{value}</{tag}>' for value in values) + "</tr>"


@pytest.fixture
def stats_dir(tmp_path):
    header = cells("th", ["CODE", "LIBELLE", "UNITE", "MAGNITUDE", "SOURCE", "TYPE", "METHODE",
                          "2020", "2021", "2022"])
    rows = "".join(cells("td", [code, "l", "u", "m", "s", "t", "o", *values])
                   for code, values in SERIES.items())
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "tab_1.html").write_bytes(f"<table>{header}{rows}</table>".encode("latin-1"))
    (tmp_path / "reserves.csv").write_text(
        "code,pays,annee_debut,annee_fin,mois,motif\n", encoding="utf-8")
    connection = sqlite3.connect(tmp_path / "stats.sqlite")
    with connection:
        connection.execute("CREATE TABLE stats (pays, code, annee, mois, valeur, unite)")
        for code, values in SERIES.items():
            for year, text in zip((2020, 2021, 2022), values):
                if text != "-":
                    connection.execute("INSERT INTO stats VALUES (?,?,?,0,?,'%')", (
                        NAMES[code[:3]], code[3:], year, float(text.replace(" ", "").replace(",", "."))))
    connection.close()
    return tmp_path


def run(stats_dir, *questions):
    path = stats_dir / "questions.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, restval="")
        writer.writeheader()
        writer.writerows({"id": f"Q{i}", "tableau": "1", "tolerance": "0.05", "unite": "%", **question}
                         for i, question in enumerate(questions, 1))
    return script.main(["--questions", str(path), "--stats-dir", str(stats_dir)])


VALUE = {"question": "Combien en 2021 ?", "type": "valeur", "reponse_attendue": "12.5", "entites": "Sénégal",
         "code_source": "KKKX1", "periode": "2021",
         "sql_reference": "SELECT pays, annee, valeur FROM stats WHERE code='X1' AND pays='Sénégal' "
                          "AND annee=2021"}


def test_prints_a_table_and_returns_zero_when_everything_matches(stats_dir, capsys):
    assert run(stats_dir, VALUE) == 0
    assert "Q1" in capsys.readouterr().out


GAPS = {
    "expected_differs_from_raw": {"reponse_attendue": "10"},
    "entity_differs_from_raw": {"entites": "Mali"},
    "query_differs_from_raw": {"sql_reference": VALUE["sql_reference"].replace("2021", "2020")},
}


@pytest.mark.parametrize("change", GAPS.values(), ids=GAPS)
def test_stops_with_code_one_at_the_first_gap(stats_dir, capsys, change):
    assert run(stats_dir, VALUE | change, VALUE) == 1
    out = capsys.readouterr().out
    assert "ÉCART Q1" in out and "Q2" not in out


def computed(kind, question, expected, entities, codes, periods, sql):
    return {"type": kind, "question": f"{question} ({periods})", "reponse_attendue": expected, "entites": entities,
            "code_source": codes, "periode": periods, "sql_reference": sql}


SELECT = "SELECT pays, annee, valeur FROM stats WHERE code='X1' AND "
CALCULATIONS = {
    "comparison_highest": computed(
        "comparaison", "Lequel avait le taux le plus élevé ?", "12.5", "Sénégal", "KKKX1;DDDX1", "2021",
        SELECT + "pays IN ('Sénégal','Mali') AND annee=2021 ORDER BY valeur DESC LIMIT 1"),
    "comparison_lowest": computed(
        "comparaison", "Lequel avait le taux le plus faible ?", "8", "Mali", "KKKX1;DDDX1", "2021",
        SELECT + "pays IN ('Sénégal','Mali') AND annee=2021 ORDER BY valeur LIMIT 1"),
    "ranking_without_the_union": computed(
        "classement", "Quels sont les deux plus élevés ?", "1000 ; 10", "Mali ; Sénégal", "*X1", "2020",
        SELECT + "pays<>'UEMOA' AND annee=2020 ORDER BY valeur DESC LIMIT 2"),
    "gap_between_two_years": computed(
        "evolution", "De combien de points a-t-il progressé ?", "2.5", "Sénégal", "KKKX1", "2020;2021",
        "SELECT pays, MAX(CASE WHEN annee=2021 THEN valeur END) - MAX(CASE WHEN annee=2020 THEN valeur END) "
        "AS valeur FROM stats WHERE code='X1' AND pays='Sénégal' AND annee IN (2020,2021) GROUP BY pays")
    | {"unite": "points de pourcentage"},
    "list_of_years": computed(
        "evolution", "Donne les valeurs.", "8 ; 9", "Mali", "DDDX1", "2021;2022",
        SELECT + "pays='Mali' AND annee IN (2021,2022) ORDER BY annee"),
    "mean": computed(
        "agregat", "Quelle est la moyenne ?", "8.5", "Mali", "DDDX1", "2021;2022",
        "SELECT pays, AVG(valeur) AS valeur FROM stats WHERE code='X1' AND pays='Mali' "
        "AND annee IN (2021,2022) GROUP BY pays"),
    "sum": computed(
        "agregat", "Quel est le montant cumulé ?", "20.5", "Sénégal ; Mali", "KKKX1;DDDX1", "2021",
        "SELECT SUM(valeur) AS valeur FROM stats WHERE code='X1' AND pays IN ('Sénégal','Mali') "
        "AND annee=2021"),
}


@pytest.mark.parametrize("question", CALCULATIONS.values(), ids=CALCULATIONS)
def test_recomputes_the_calculation_from_the_raw_page(stats_dir, question):
    assert run(stats_dir, question) == 0
    wrong = question | {"reponse_attendue": "7777"}
    assert run(stats_dir, wrong) == 1


def refusal(code, period, notes="donnée absente : test", expected=""):
    return {"type": "refus", "question": f"Combien en {period[:4]} ?", "code_source": code, "periode": period,
            "notes": notes, "reponse_attendue": expected}


def test_accepts_a_refusal_when_the_raw_cell_is_empty(stats_dir):
    assert run(stats_dir, refusal("KKKX1", "2022")) == 0


def test_accepts_a_refusal_when_the_value_is_excluded(stats_dir):
    (stats_dir / "reserves.csv").write_text(
        "code,pays,annee_debut,annee_fin,mois,motif\nX1,D,2021,2021,,fausse\n", encoding="utf-8")
    connection = sqlite3.connect(stats_dir / "stats.sqlite")
    with connection:
        connection.execute("DELETE FROM stats WHERE pays='Mali' AND annee=2021")
    connection.close()
    assert run(stats_dir, refusal("DDDX1", "2021")) == 0


WRONG_REFUSALS = {
    "value_is_published": refusal("KKKX1", "2021"),
    "no_reason": refusal("KKKX1", "2022", notes=""),
    "answer_given": refusal("", "", notes="hors périmètre : test", expected="3"),
}


@pytest.mark.parametrize("question", WRONG_REFUSALS.values(), ids=WRONG_REFUSALS)
def test_rejects_an_unjustified_refusal(stats_dir, question):
    assert run(stats_dir, question) == 1


def test_accepts_a_refusal_that_needs_no_data(stats_dir):
    assert run(stats_dir, refusal("", "", notes="hors périmètre : question sur les textes")) == 0


def test_reads_the_raw_pages_without_the_loading_code():
    tree = ast.parse(Path(script.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not imported & {"src.stats.page", "src.stats.load", "src.stats"}


STATS_DIR = script.ROOT / "corpus" / "stats"


@pytest.mark.skipif(not (STATS_DIR / "raw").exists() or not (STATS_DIR / "stats.sqlite").exists(),
                    reason="pages brutes EDEN ou stats.sqlite absentes")
def test_the_sixty_questions_match_the_raw_pages(capsys):
    assert script.main([]) == 0, capsys.readouterr().out
    assert "60 questions vérifiées" in capsys.readouterr().out


WRONG_FIELDS = {
    "unit_differs_from_the_base": ({"unite": "milliards de FCFA"}, "unité"),
    "year_absent_from_the_question": ({"question": "Combien en 2022 ?"}, "2021"),
}


@pytest.mark.parametrize("change, reason", WRONG_FIELDS.values(), ids=WRONG_FIELDS)
def test_stops_on_a_wrong_unit_or_year(stats_dir, capsys, change, reason):
    assert run(stats_dir, VALUE | change) == 1
    assert reason in capsys.readouterr().out


def test_a_range_of_years_needs_only_its_two_ends_in_the_question(stats_dir):
    question = CALCULATIONS["list_of_years"] | {"periode": "2020;2021;2022", "code_source": "DDDX1",
                                                "question": "Valeurs de 2020 à 2022 ?",
                                                "reponse_attendue": "1000 ; 8 ; 9",
                                                "sql_reference": SELECT + "pays='Mali' AND annee "
                                                "IN (2020,2021,2022) ORDER BY annee"}
    assert run(stats_dir, question) == 0


def test_stops_on_a_tolerance_wider_than_allowed(stats_dir, capsys):
    assert run(stats_dir, VALUE | {"tolerance": "0.5"}) == 1
    assert "ÉCART Q1 : tolérance" in capsys.readouterr().out


@pytest.mark.parametrize("tolerance", ["0.05", "0.1"])
def test_allows_half_a_percent_or_the_last_shown_decimal(stats_dir, capsys, tolerance):
    assert run(stats_dir, VALUE | {"tolerance": tolerance}) == 0
    assert "TOLÉRANCE" not in capsys.readouterr().out
