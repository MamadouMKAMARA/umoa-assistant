"""Relit les réponses attendues des questions chiffrées dans le HTML brut d'EDEN (ticket 05).

Usage : `.venv/bin/python scripts/verify_stats_questions.py`

La lecture des pages est volontairement indépendante du chargement : expressions régulières ici,
`html.parser` là-bas, code de série complet (préfixe du pays compris), et aucun import de
`src.stats.page` ni de `src.stats.load`. Une erreur du chargement ne peut donc pas se confirmer
elle-même. Code de retour 1 au premier écart.
"""
import argparse
import csv
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stats.execute import QueryRefused, run_query  # noqa: E402

# Préfixe du code de série complet -> pays.
COUNTRIES = {"BBB": "Bénin", "CCC": "Burkina Faso", "AAA": "Côte d'Ivoire", "SSS": "Guinée-Bissau",
             "DDD": "Mali", "HHH": "Niger", "KKK": "Sénégal", "TTT": "Togo", "ZZZ": "UEMOA"}


class Mismatch(Exception):
    pass


def read_raw(path: Path) -> dict:
    """code complet -> {période telle qu'en tête de colonne : valeur ou None}."""
    series, periods = {}, []
    page = path.read_bytes().decode("latin-1")
    # Les tableaux sont emboîtés : on coupe à chaque ouverture de ligne, pas à la fermeture.
    for row in re.split(r"<tr\b", page, flags=re.I)[1:]:
        row = row.split("</tr>")[0]
        cells = [html.unescape(cell).strip()
                 for cell in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.S | re.I)]
        if cells and cells[0] == "CODE":
            periods = cells[7:]
        elif periods and len(cells) == 7 + len(periods):
            series[cells[0]] = {period: None if text == "-" else float("".join(text.split()).replace(",", "."))
                                for period, text in zip(periods, cells[7:])}
    return series


def header(period: str) -> str:
    """« 2024-06 » -> « JUN2024 » ; une année reste telle quelle."""
    months = "JAN FEV MAR AVR MAI JUN JUL AUG SEP OCT NOV DEC".split()
    year, _, month = period.partition("-")
    return f"{months[int(month) - 1]}{year}" if month else year


def check_close(label: str, expected: list, got: list, tolerance: float) -> None:
    if len(expected) != len(got) or any(abs(a - b) > tolerance + 1e-9 for a, b in zip(expected, got)):
        raise Mismatch(f"{label} : attendu {expected}, lu {got}")


def recompute(question: dict, series: dict) -> tuple[list[float], list[str]]:
    """Valeurs et pays de la réponse, refaits à partir des cellules brutes."""
    codes = question["code_source"].split(";")
    if question["code_source"].startswith("*"):  # tous les États, sans l'agrégat de l'Union
        codes = [code for code in series if code[3:] == codes[0][1:] and code[:3] != "ZZZ"]
    cells = []
    for code in codes:
        for period in question["periode"].split(";"):
            value = series.get(code, {}).get(header(period))
            if value is None:
                raise Mismatch(f"cellule absente du brut : {code}, {period}")
            cells.append((value, COUNTRIES[code[:3]]))
    kind = question["type"]
    if kind in ("comparaison", "classement"):
        # Le sens est lu dans la question, pas dans la requête de référence.
        lowest = "faible" in question["question"].lower()
        cells.sort(key=lambda cell: cell[0], reverse=not lowest)
        size = len(question["reponse_attendue"].split(";"))
        if size < len(cells) and cells[size - 1][0] == cells[size][0]:
            raise Mismatch(f"ex aequo au rang {size} : {cells[size - 1][0]}")
        cells = cells[:size]
    values, countries = [value for value, _ in cells], [country for _, country in cells]
    if kind == "evolution" and ";" not in question["reponse_attendue"]:
        values = [values[-1] - values[0]]  # « de combien » : dernière année moins première
    elif kind == "agregat":
        total = sum(values)
        values = [total / len(values) if "moyenne" in question["question"].lower() else total]
    return values, countries


def answer_query(question: dict, stats_dir: Path) -> tuple[list[float], list[str]]:
    result = run_query(stats_dir / "stats.sqlite", question["sql_reference"])
    values = [row[result.columns.index("valeur")] for row in result.rows]
    countries = [row[result.columns.index("pays")] for row in result.rows] if "pays" in result.columns else []
    return values, countries


# Motifs de refus d'une question chiffrée, écrits en tête de `notes`.
REASONS = ("donnée absente", "hors périmètre", "pays hors zone", "question non chiffrée")


def check_refusal(question: dict, stats_dir: Path) -> str:
    reason = next((r for r in REASONS if question["notes"].startswith(r)), None)
    if reason is None:
        raise Mismatch(f"refus sans motif reconnu ({', '.join(REASONS)})")
    if question["reponse_attendue"]:
        raise Mismatch("un refus n'a pas de réponse attendue")
    if reason != "donnée absente":
        return reason
    code, period = question["code_source"], question["periode"]
    value = read_raw(stats_dir / "raw" / f"tab_{question['tableau']}.html")[code][header(period)]
    if value is None:
        return f"{reason} (cellule vide)"
    # Le préfixe répète la lettre du pays : « KKK » -> K, comme dans reserves.csv.
    year, _, month = period.partition("-")
    with (stats_dir / "reserves.csv").open(encoding="utf-8", newline="") as handle:
        excluded = any(row["code"] == code[3:] and row["pays"] in ("*", code[0])
                       and int(row["annee_debut"]) <= int(year) <= int(row["annee_fin"])
                       and row["mois"] in ("", month.lstrip("0")) for row in csv.DictReader(handle))
    if not excluded:
        raise Mismatch(f"la valeur est publiée et non exclue : {code}, {period} = {value}")
    left = run_query(stats_dir / "stats.sqlite",
                     f"SELECT valeur FROM stats WHERE code='{code[3:]}' AND annee={int(year)} "
                     f"AND mois={int(month or 0)} AND pays='{COUNTRIES[code[:3]].replace(chr(39), chr(39) * 2)}'")
    if left.rows:
        raise Mismatch(f"la valeur exclue est encore dans stats : {code}, {period}")
    return f"{reason} (valeur exclue)"


def check_years(question: dict) -> None:
    """La question doit dire l'année ; pour une plage continue, ses deux bornes suffisent."""
    years = sorted({int(period[:4]) for period in question["periode"].split(";") if period})
    if years and years == list(range(years[0], years[-1] + 1)):
        years = [years[0], years[-1]]
    for year in years:
        if str(year) not in question["question"]:
            raise Mismatch(f"l'année {year} de `periode` n'est pas dans la question")


def check_unit(question: dict, values: int, stats_dir: Path) -> None:
    """L'unité annoncée est celle de `stats` pour les séries lues."""
    units = set()
    for code in question["code_source"].split(";"):
        series = code[1:] if code.startswith("*") else code[3:]  # sans le préfixe du pays
        rows = run_query(stats_dir / "stats.sqlite",
                         f"SELECT MIN(unite), MAX(unite) FROM stats WHERE code='{series}'").rows
        units.update(rows[0])
    if question["type"] == "evolution" and values == 1 and units == {"%"}:
        units = {"points de pourcentage"}  # écart entre deux pourcentages
    if units != {question["unite"]}:
        raise Mismatch(f"unité : annoncée « {question['unite']} », dans stats {sorted(map(str, units))}")


def check_tolerance(question: dict) -> None:
    """Refuse une tolérance au-delà de 0,5 % de la réponse et de sa dernière décimale affichée."""
    tolerance = float(question["tolerance"])
    for text in question["reponse_attendue"].split(";"):
        decimals = len(text.strip().partition(".")[2])
        limit = max(0.005 * abs(float(text)), 10.0 ** -decimals)
        if tolerance > limit + 1e-12:
            raise Mismatch(f"tolérance {tolerance:g} pour la réponse {text.strip()} (au plus {limit:.4g})")


def verify(question: dict, stats_dir: Path) -> str:
    """Lève `Mismatch` au premier écart ; rend le résumé affiché."""
    check_years(question)
    if question["type"] == "refus":
        return check_refusal(question, stats_dir)
    series = read_raw(stats_dir / "raw" / f"tab_{question['tableau']}.html")
    expected = [float(text) for text in question["reponse_attendue"].split(";")]
    entities = [name.strip() for name in question["entites"].split(";")]
    tolerance = float(question["tolerance"])
    values, countries = recompute(question, series)
    check_close("réponse attendue et brut", expected, values, tolerance)
    check_unit(question, len(expected), stats_dir)
    check_tolerance(question)
    # Dans un classement, l'ordre des pays compte.
    same = entities == countries if question["type"] == "classement" else set(entities) == set(countries)
    if not same:
        raise Mismatch(f"pays : attendu {entities}, lu {countries}")
    got, got_countries = answer_query(question, stats_dir)
    check_close("requête de référence et brut", values, got, tolerance)
    if got_countries and set(got_countries) != set(entities):
        raise Mismatch(f"pays rendus par la requête : {got_countries}, attendus {entities}")
    return f"{' ; '.join(f'{value:.10g}' for value in values)} ({' ; '.join(entities)})"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Vérifie les réponses attendues dans le HTML brut.")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions_chiffres.csv")
    parser.add_argument("--stats-dir", type=Path, default=ROOT / "corpus" / "stats")
    args = parser.parse_args(argv)
    with args.questions.open(encoding="utf-8", newline="") as handle:
        questions = list(csv.DictReader(handle))
    for question in questions:
        try:
            summary = verify(question, args.stats_dir)
        except (Mismatch, QueryRefused, OSError, ValueError, KeyError) as error:
            print(f"ÉCART {question['id']} : {error}")
            return 1
        print(f"{question['id']:5} {question['type']:12} OK  {summary}")
    print(f"{len(questions)} questions vérifiées, aucun écart.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
