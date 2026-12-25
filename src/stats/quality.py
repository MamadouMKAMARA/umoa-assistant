"""Contrôle de qualité des statistiques chargées.

Usage : python -m src.stats.quality [--csv FICHIER]

L'outil signale les valeurs suspectes ; il n'exclut rien et ne modifie jamais reserves.csv :
seule une personne qui a relu la source y ajoute une ligne (D-057).
"""
import argparse
import csv
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from src.stats.download import STATS_DIR, read_csv


@dataclass(frozen=True, order=True)
class Signal:
    code: str
    pays: str
    annee: int
    mois: int
    regle: str
    valeur: float
    reserve: bool  # déjà dans reserves.csv


@dataclass
class Data:
    values: dict  # (code, pays, annee, mois) -> valeur
    units: dict  # code -> unité affichée
    labels: dict  # code -> libellé complet
    imeco: list  # codes du tableau IMECO, dans l'ordre de la source
    tables: dict = field(default_factory=dict)  # tableau -> ses codes


IMECO = 39  # tableau « Principaux indicateurs macroéconomiques »
GDP = "SR1015A0BP"  # PIB nominal
REVENUE = "FP1002A0AP"  # recettes totales de l'État, hors dons


def read_base(path: Path) -> Data:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        values = {tuple(row[:4]): row[4] for row in connection.execute(
            "SELECT indicateur, pays, annee, mois, valeur FROM observation")}
        units = dict(connection.execute("SELECT code, unite_affichee FROM indicateur"))
        labels = dict(connection.execute("SELECT code, libelle_complet FROM indicateur"))
        imeco = [row[0] for row in connection.execute(
            "SELECT indicateur FROM indicateur_tableau WHERE tableau = ? ORDER BY rang", (IMECO,))]
        tables = {}
        for code, table in connection.execute("SELECT indicateur, tableau FROM indicateur_tableau"):
            tables.setdefault(table, set()).add(code)
    finally:
        connection.close()
    return Data(values, units, labels, imeco, tables)


def percentage_out_of_bounds(data: Data):
    return [key for key, value in data.values.items()
            if data.units[key[0]] == "%" and abs(value) > 1000]


def period_index(year: int, month: int) -> int:
    """Rang d'une période : deux périodes voisines diffèrent de 1."""
    return year * 12 + month - 1 if month else year


def timelines(data: Data) -> dict:
    """(code, pays, mensuel) -> {rang de la période: clé de l'observation}."""
    lines = {}
    for key in data.values:
        code, country, year, month = key
        lines.setdefault((code, country, bool(month)), {})[period_index(year, month)] = key
    return lines


# Cours, taux et indices : les unités pour lesquelles un saut d'un facteur 10 est anormal.
RATE_UNITS = {"%", "FCFA pour une unité", "FCFA pour 100 unités", "indice",
              "points de service pour 10 000 adultes", "points de service pour 1 000 km²"}


def tenfold_jump(data: Data):
    found = []
    for (code, _, monthly), line in timelines(data).items():
        if monthly or data.units[code] not in RATE_UNITS:
            continue
        for index, key in line.items():
            if index - 1 not in line:
                continue
            before, after = data.values[line[index - 1]], data.values[key]
            if before * after > 0 and max(abs(before), abs(after)) >= 10 * min(abs(before), abs(after)):
                found.append(key)
    return found


def runs_of_three(indexes) -> set:
    """Rangs appartenant à une suite d'au moins 3 périodes consécutives."""
    present = set(indexes)
    return {i + offset for i in present if {i, i + 1, i + 2} <= present for offset in (0, 1, 2)}


def shared_zeros(data: Data):
    periods = {}
    for key, value in data.values.items():
        code, _, year, month = key
        by_period = periods.setdefault((code, bool(month)), {})
        by_period.setdefault(period_index(year, month), []).append((key, value))
    found = []
    for by_period in periods.values():
        zero = [i for i, items in by_period.items() if all(value == 0 for _, value in items)]
        found += [key for i in runs_of_three(zero) for key, _ in by_period[i]]
    return found


# Unités de montant -> facteur vers les milliards de FCFA.
AMOUNT_UNITS = {"milliards de FCFA": 1, "millions de FCFA": 0.001}
GDP_RATIO_LABEL = re.compile(r"en % du PIB|sur PIB \(en %\)")


def gdp_ratio(data: Data):
    """Dans IMECO, un ratio au PIB suit la ligne du montant dont il est calculé."""
    found = []
    for parent, ratio in zip(data.imeco, data.imeco[1:]):
        if not GDP_RATIO_LABEL.search(data.labels[ratio]) or data.units[parent] not in AMOUNT_UNITS:
            continue
        for key, value in data.values.items():
            if key[0] != ratio:
                continue
            amount, gdp = data.values.get((parent, *key[1:])), data.values.get((GDP, *key[1:]))
            if amount is None or not gdp:
                continue
            amount *= AMOUNT_UNITS[data.units[parent]]
            gdp *= AMOUNT_UNITS[data.units[GDP]]
            if abs(value - 100 * amount / gdp) > 2:
                found.append(key)
    return found


MEMBERS = "BCASDHKT"


def union_far_from_sum(data: Data):
    found = []
    for key, value in data.values.items():
        code, country, year, month = key
        if country != "Z" or data.units[code] not in AMOUNT_UNITS:
            continue
        members = [data.values.get((code, member, year, month)) for member in MEMBERS]
        if None not in members and abs(value - sum(members)) > 0.5 * abs(sum(members)):
            found.append(key)
    return found


def off_both_neighbours(data: Data):
    """Niveaux seulement : un solde ou une variation, qui change de signe, n'est pas jugé."""
    signed = {code for (code, *_), value in data.values.items() if value < 0}
    found = []
    for (code, _, _), line in timelines(data).items():
        if code in signed:
            continue
        for index, key in line.items():
            if index - 1 not in line or index + 1 not in line:
                continue
            value = data.values[key]
            around = (data.values[line[index - 1]], data.values[line[index + 1]])
            if value > 0 and min(around) > 0 and (value >= 8 * max(around) or 8 * value <= min(around)):
                found.append(key)
    return found


def country_zeros(data: Data):
    with_values = {code for (code, *_), value in data.values.items() if value != 0}
    found = []
    for (code, _, _), line in timelines(data).items():
        if code in with_values:
            zero = [i for i, key in line.items() if data.values[key] == 0]
            found += [line[i] for i in runs_of_three(zero)]
    return found


def annual_far_from_months(data: Data):
    """Compare un cours annuel à la série mensuelle de même libellé (« Cours du ..., moyenne »)."""
    monthly = {data.labels[code].rsplit(", ", 1)[0]: code
               for code, _, _, month in data.values if month}
    found = []
    for key, value in data.values.items():
        code, country, year, month = key
        other = monthly.get(data.labels[code].rsplit(", ", 1)[0])
        if month or not data.units[code].startswith("FCFA pour") or other is None:
            continue
        months = [data.values.get((other, country, year, m)) for m in range(1, 13)]
        if None in months or data.units[other] != data.units[code]:
            continue
        mean = sum(months) / 12
        if abs(value - mean) > 0.05 * abs(mean):
            found.append(key)
    return found


# Tableaux visés par les règles de cohérence.
TOFE, TIB, PEG = 2, 35, 46


def position_part_over_total(data: Data):
    """Position extérieure : « Total - Partie » ; une partie plus grande que son total condamne le bloc
    entier du pays cette année-là (on ne sait pas quelle ligne est fausse)."""
    codes = data.tables.get(PEG, set())
    by_label = {data.labels[code]: code for code in codes}
    pairs = [(code, by_label.get(data.labels[code].rsplit(" - ", 1)[0])) for code in codes
             if " - " in data.labels[code]]
    broken = set()
    for key, value in data.values.items():
        for child, parent in pairs:
            total = data.values.get((parent, *key[1:])) if key[0] == child else None
            if total is not None and abs(value) > abs(total) + max(1, 0.01 * abs(total)):
                broken.add(key[1:])
    return [key for key in data.values if key[0] in codes and key[1:] in broken]


def zero_interest_rate(data: Data):
    codes = data.tables.get(TIB, set())
    return [key for key, value in data.values.items() if key[0] in codes and value == 0]


def isolated_interest_rate(data: Data):
    """Au-delà de 20 % et de 3 fois la médiane des 6 mois d'avant et des 6 mois d'après (zéros exclus)."""
    codes = data.tables.get(TIB, set())
    found = []
    for (code, _, monthly), line in timelines(data).items():
        if code not in codes or not monthly:
            continue
        for index, key in line.items():
            near = [data.values[line[i]] for i in range(index - 6, index + 7) if i != index and i in line]
            near = [value for value in near if value != 0]
            if near and data.values[key] > max(20, 3 * median(near)):
                found.append(key)
    return found


def tofe_zero(data: Data):
    """Suite de zéros d'un poste du TOFE qui vaut plus de 1 % des recettes l'année d'avant ou d'après."""
    codes = data.tables.get(TOFE, set())

    def large(key):
        revenue = data.values.get((REVENUE, *key[1:]))
        return bool(revenue) and abs(data.values[key]) > 0.01 * abs(revenue)

    found = []
    for (code, _, _), line in timelines(data).items():
        if code not in codes:
            continue
        run = []
        for index in sorted(line):
            if data.values[line[index]] != 0 or index - 1 in run:
                continue
            run = [index]
            while run[-1] + 1 in line and data.values[line[run[-1] + 1]] == 0:
                run.append(run[-1] + 1)
            if any(i in line and large(line[i]) for i in (index - 1, run[-1] + 1)):
                found += [line[i] for i in run]
    return found


def union_tofe(data: Data):
    """Agrégat UEMOA du TOFE : sans un État écarté pour ses zéros, ou à plus de 10 % de leur somme."""
    codes = data.tables.get(TOFE, set())
    missing = {(code, year) for code, country, year, _ in tofe_zero(data) if country != "Z"}
    found = []
    for key, value in data.values.items():
        code, country, year, month = key
        if country != "Z" or code not in codes:
            continue
        members = [data.values.get((code, member, year, month)) for member in MEMBERS]
        if (code, year) in missing:
            found.append(key)
        elif None not in members and abs(value - sum(members)) > max(1, 0.1 * abs(sum(members))):
            found.append(key)
    return found


RULES = {"peg_partie_sur_total": position_part_over_total,
         "union_tofe": union_tofe,
         "tofe_zero": tofe_zero,
         "taux_isole": isolated_interest_rate,
         "taux_nul": zero_interest_rate,
         "pourcentage_hors_bornes": percentage_out_of_bounds,
         "saut_x10": tenfold_jump,
         "zeros_partages": shared_zeros,
         "ratio_pib": gdp_ratio,
         "union_vs_somme": union_far_from_sum,
         "rupture_voisines": off_both_neighbours,
         "zeros_pays": country_zeros,
         "cours_annuel_vs_mensuel": annual_far_from_months}


def covers(reserve: dict, key: tuple) -> bool:
    """Vrai si la ligne de reserves.csv vise cette observation."""
    code, country, year, month = key
    return (reserve["code"] == code and reserve["pays"] in ("*", country)
            and int(reserve["annee_debut"]) <= year <= int(reserve["annee_fin"])
            and reserve["mois"] in ("", str(month)))


@dataclass
class Result:
    signals: list[Signal]
    unmatched: list[dict]  # lignes de reserves.csv qu'aucune règle ne retrouve


def check(stats_dir: Path) -> Result:
    data = read_base(stats_dir / "bceao.sqlite")
    reserves = read_csv(stats_dir / "reserves.csv")
    signals = sorted(
        Signal(*key, name, data.values[key], any(covers(row, key) for row in reserves))
        for name, rule in RULES.items() for key in rule(data))
    keys = {(s.code, s.pays, s.annee, s.mois) for s in signals}
    return Result(signals, [row for row in reserves if not any(covers(row, key) for key in keys)])


CSV_FIELDS = ["code", "pays", "annee", "mois", "valeur", "regle", "reserve"]


def csv_row(signal: Signal) -> list:
    return [signal.code, signal.pays, signal.annee, signal.mois, signal.valeur, signal.regle,
            "oui" if signal.reserve else "non"]


def main(argv=None, stats_dir: Path = STATS_DIR) -> None:
    parser = argparse.ArgumentParser(description="Signale les valeurs suspectes.")
    parser.add_argument("--csv", type=Path, metavar="FICHIER", help="écrit tous les signalements")
    args = parser.parse_args(argv)
    result = check(stats_dir)
    new = [signal for signal in result.signals if not signal.reserve]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    writer.writerows(map(csv_row, new))
    for name in RULES:
        total = sum(signal.regle == name for signal in result.signals)
        print(f"{name} : {sum(signal.regle == name for signal in new)} nouveaux sur {total}")
    for row in result.unmatched:
        month = f" mois {row['mois']}" if row["mois"] else ""
        print(f"non retrouvée : {row['code']} {row['pays']} "
              f"{row['annee_debut']}-{row['annee_fin']}{month}")
    if args.csv:
        # Le seul fichier écrit par l'outil ; jamais la liste des réserves.
        if args.csv.resolve() == (stats_dir / "reserves.csv").resolve():
            parser.error("--csv ne peut pas désigner reserves.csv")
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            output = csv.writer(handle, lineterminator="\n")
            output.writerow(CSV_FIELDS)
            output.writerows(map(csv_row, result.signals))


if __name__ == "__main__":
    main()
