"""Chaque libellé complété doit dire ce que dit sa ligne source (audit du lot 2)."""
import csv
import re
import sqlite3

import pytest

from src.stats.download import STATS_DIR
from src.stats.match import content, plain

pytestmark = pytest.mark.skipif(not (STATS_DIR / "bceao.sqlite").exists(), reason="bceao.sqlite absent")

# Renvois de la source : « (R2 - D3) », « (D51) », « (3) », « 1 - ».
REFERENCES = re.compile(r"\((?:[^()]*\b[RD][0-9][^()]*|[0-9+ ]+)\)|^ *[0-9] ?-")
# Mots de la source qu'un tableau répète sur chaque ligne et que le libellé complet remplace.
BY_TABLE = {47: "accordes declares", 48: "agregats monnaie", 3: "milliards fcfa cfa f", 17: "milliards fcfa cfa f", 39: "milliards fcfa cfa f"}
# Réécritures relues une à une : mot de la source absent du libellé complet.
REWRITTEN = {
    "FP1045A0AP": "issues", "FP1060A0AP": "par", "FP1061A0AP": "par", "FP1074A0AP": "interieur",
    "FP1096A0AP": "sur", "FP1038A0AP": "divers", "FP3018A0FA": "service", "SE1460A0AP": "memoire",
    "SE1487A0AP": "b export import", "SE1488A0AP": "sur", "SE1489A0AP": "sur", "SE2028A0AP": "b",
    "SF1420A0AP": "interieures", "SF2032A0AP": "pnb", "SF3211M0AP": "sur", "SF3212M0AP": "sur",
    "SF2269A0AP": "textilles", "SF2317A0AP": "textilles", "SF2365A0AP": "textilles",
    "SF2328A0AP": "ba timents", "SF2376A0AP": "ba timents", "SR3017A0BP": "ensemble", "SF1408A0AP": "monnaie",
}
# « n f » : « non financiers », sous-entendu par « biens et services ».
for code in ("SR1023A0BP", "SR1023A0BQ", "SR1024A0BP", "SR1024A0BQ"):
    REWRITTEN[code] = "n f"
# Deux tableaux publient les mêmes lignes : le libellé doit dire lequel.
SAYS_TABLE = {3: "nominale", 17: "constants", 29: "mensuelle", 30: "annuel"}


def read():
    connection = sqlite3.connect(f"{(STATS_DIR / 'bceao.sqlite').as_uri()}?mode=ro", uri=True)
    try:
        source = dict(connection.execute("SELECT code, libelle FROM indicateur"))
        tables, lines = {}, {}
        for code, table, rank in connection.execute(
                "SELECT indicateur, tableau, rang FROM indicateur_tableau ORDER BY tableau, rang"):
            tables.setdefault(code, []).append(table)
            lines.setdefault(table, []).append(code)
    finally:
        connection.close()
    with (STATS_DIR / "libelles.csv").open(encoding="utf-8", newline="") as handle:
        completed = {row["code"]: row for row in csv.DictReader(handle)}
    return source, tables, lines, completed


SOURCE, TABLES, LINES, COMPLETED = read() if (STATS_DIR / "bceao.sqlite").exists() else ({}, {}, {}, {})


def parent(code):
    """La ligne parente citée dans `preuve` : « sous « X » »."""
    found = re.search(r"sous « ([^»]+?) »", " ".join(COMPLETED.get(code, {}).get("preuve", "").split()))
    return found and found[1]


def own_words(code):
    found = content(REFERENCES.sub(" ", SOURCE[code]))
    for table in TABLES[code]:
        found -= content(BY_TABLE.get(table, ""))
    return found - content(REWRITTEN.get(code, ""))


def words(code):
    """Les mots principaux de la ligne source ; « (en % du PIB) » prend ceux de sa ligne parente, et
    « Secondaire » le titre de son groupe (« Contribution à la croissance : … »)."""
    if SOURCE[code].strip() == "(en % du PIB)":
        return own_words(LINES[39][LINES[39].index(code) - 1]) | {"pib"}
    above = parent(code) or ""
    return own_words(code) | (content(REFERENCES.sub(" ", above.split(":")[0].replace("(%)", "")))
                              if ":" in above else set())


def says(code, label):
    """Le libellé convient à la ligne source de `code`."""
    return words(code) <= content(label) and all(
        word in plain(label) for table, word in SAYS_TABLE.items() if table in TABLES[code])


def test_every_completed_label_says_what_its_source_line_says():
    wrong = {code: (sorted(words(code) - content(row["libelle_complet"])), row["libelle_complet"])
             for code, row in COMPLETED.items() if not says(code, row["libelle_complet"])}
    assert wrong == {}


def test_swapping_any_two_completed_labels_is_detected():
    label = {code: row["libelle_complet"] for code, row in COMPLETED.items()}
    unnoticed = [(a, b) for a in label for b in label
                 if a < b and says(a, label[b]) and says(b, label[a])]
    assert unnoticed == []


AMBIGUOUS = {"DONS", "BCEAO", "(en % du PIB)", "Secteur secondaire", "Secteur tertiaire", "Secondaire",
             "Tertiaire"}


def test_an_ambiguous_source_line_is_proved_by_its_parent_line():
    """« DONS », « BCEAO », « (en % du PIB) » seuls ne disent pas de quoi il s'agit."""
    missing = []
    for code, row in COMPLETED.items():
        table = TABLES[code][0]
        if table not in (2, 39) or SOURCE[code].strip() not in AMBIGUOUS:
            continue
        above = [" ".join(SOURCE[line].split()) for line in LINES[table][: LINES[table].index(code)]]
        if parent(code) not in above:
            missing.append((code, SOURCE[code]))
    assert missing == []
