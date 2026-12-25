"""Chargement des bruts EDEN dans SQLite.

Usage : python -m src.stats.load

Écrit `corpus/stats/bceao.sqlite` (complet) et `corpus/stats/stats.sqlite` (la seule table `stats`,
sans les valeurs exclues). Au moindre doute, le chargement s'arrête : aucune valeur n'est devinée.
"""
import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from src.stats.download import STATS_DIR, read_csv
from src.stats.page import PageError, parse_page

# Nombre à la française, toujours trois décimales : « 1 234,560 » ou « 13712,660 ».
NUMBER = re.compile(r"-?([0-9]{1,3}([ \xa0][0-9]{3})+|[0-9]+),[0-9]{3}")

# En-têtes mensuels d'EDEN (« JAN2015 » ... « DEC2026 »).
MONTHS = ["JAN", "FEV", "MAR", "AVR", "MAI", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
# Première lettre du code de série -> nom affiché ; Z est l'agrégat de l'Union.
COUNTRIES = {
    "B": "Bénin", "C": "Burkina Faso", "A": "Côte d'Ivoire", "S": "Guinée-Bissau", "D": "Mali",
    "H": "Niger", "K": "Sénégal", "T": "Togo", "Z": "UEMOA",
}
UNION = "Z"
# Titre de bloc de la page -> lettre du pays.
HEADINGS = {
    "BENIN": "B", "BURKINA FASO": "C", "COTE D'IVOIRE": "A", "GUINEE BISSAU": "S", "MALI": "D",
    "NIGER": "H", "SENEGAL": "K", "TOGO": "T", "UEMOA": UNION, "ENSEMBLE UMOA": UNION,
}
# Tableaux que la source ne publie que pour l'Union, bien qu'on demande tous les pays.
UNION_ONLY_TABLES = {"29", "30", "31"}
# Graphies de la source, en minuscules.
MAGNITUDES = {"milliards": "milliards", "milliars": "milliards", "millions": "millions",
              "aucune": "", "unites": ""}
UNITS = {
    ("fcfa", "milliards"): "milliards de FCFA",
    ("f cfa", "milliards"): "milliards de FCFA",
    ("f. cfa", "milliards"): "milliards de FCFA",
    ("fcfa", "millions"): "millions de FCFA",
    ("pourcentage", ""): "%",
    ("fcfa/unite", ""): "FCFA pour une unité",
    ("fcfa/unité", ""): "FCFA pour une unité",
    ("fcfa/100 unites", ""): "FCFA pour 100 unités",
    ("fcfa/ 100 unites", ""): "FCFA pour 100 unités",
    ("unite", ""): "nombre",
    ("indice", ""): "indice",
}
# Métadonnées qu'un pays peut laisser vides quand un autre les donne.
COMPLETABLE = ("libelle", "unite", "magnitude")
# Unités que libelles.csv peut imposer quand la source ne dit rien ou se trompe.
DISPLAY_UNITS = set(UNITS.values()) | {
    "indice (2023 = 100)",  # indice des prix : base écrite par la source (tableau 5)
    "points de pourcentage",
    "points de service pour 10 000 adultes",
    "points de service pour 1 000 km²",
}


class LoadError(Exception):
    """Chargement arrêté : aucune base n'est écrite."""


@dataclass
class Report:
    cells: dict[str, int] = field(default_factory=dict)  # cellules non vides lues, par tableau
    orphans: list[tuple[str, int]] = field(default_factory=list)  # lignes sans code : tableau, valeurs
    unlabelled: list[str] = field(default_factory=list)  # séries sans libellé, hors de stats
    # séries dont un pays laisse libellé ou unité vides, complétés par un autre pays
    completed: list[str] = field(default_factory=list)
    # valeurs visées par ligne de reserves.csv : (code, pays, début, fin[, mois]) -> nombre
    excluded: dict[tuple, int] = field(default_factory=dict)
    stats_rows: int = 0


def parse_number(text: str, cell: str) -> float | None:
    """Valeur d'une cellule ; « - » veut dire absent."""
    if text == "-":
        return None
    if not NUMBER.fullmatch(text):
        raise LoadError(f"cellule illisible ({cell}) : {text!r}")
    return float(text.replace(" ", "").replace("\xa0", "").replace(",", "."))


def parse_period(text: str) -> tuple[int, int]:
    """(année, mois) d'un en-tête de colonne ; mois 0 pour une valeur annuelle."""
    match = re.fullmatch(rf"({'|'.join(MONTHS)})?(\d{{4}})", text)
    if not match:
        raise LoadError(f"période illisible : {text!r}")
    return int(match[2]), MONTHS.index(match[1]) + 1 if match[1] else 0


def requested(params: str) -> tuple[set[str], list[tuple[int, int]]]:
    """Pays et périodes demandés à la source, lus dans les `parametres` du manifeste."""
    frequency, countries, first, last = params.split("*")[:4]
    if frequency == "A":
        periods = [(year, 0) for year in range(int(first), int(last) + 1)]
    else:
        (month, year), (last_month, last_year) = (map(int, text.split(";")) for text in (first, last))
        periods = [(index // 12, index % 12 + 1)
                   for index in range(year * 12 + month - 1, last_year * 12 + last_month)]
    return set(countries.split(";")), periods


def check_request(table: dict, blocks: list) -> None:
    """La page doit contenir les pays et les périodes demandés, ni plus ni moins."""
    countries, periods = requested(table["parametres"])
    got = {HEADINGS.get(block.country) for block in blocks}
    if got != countries and not (got == {UNION} and table["id"] in UNION_ONLY_TABLES):
        missing, extra = sorted(countries - got), sorted(map(str, got - countries))
        raise LoadError(f"tab_{table['id']}.html : pays manquants {missing}, en trop {extra}")
    for block in blocks:
        if [parse_period(text) for text in block.periods] != periods:
            raise LoadError(f"tab_{table['id']}.html : périodes différentes de la demande "
                            f"({block.country})")


def read_sources(stats_dir: Path, report: Report):
    """Lit les bruts du manifeste et refuse toute contradiction entre deux tableaux."""
    tables = read_csv(stats_dir / "manifeste.csv")
    indicators, observations, links = {}, {}, {}
    completed = set()
    for table in tables:
        rank = report.cells[table["id"]] = 0
        body = (stats_dir / "raw" / f"tab_{table['id']}.html").read_bytes()
        if hashlib.sha256(body).hexdigest() != table["sha256"]:
            raise LoadError(f"tab_{table['id']}.html : empreinte différente du manifeste")
        try:
            blocks = parse_page(body)
        except PageError as error:
            raise LoadError(f"tab_{table['id']}.html : {error}") from error
        for block in blocks:
            found = 0
            for cells in block.rows:
                if not cells[0]:
                    if any(cells[1:7]):
                        raise LoadError(f"tab_{table['id']}.html : ligne sans code mais décrite "
                                        f"({cells[1:7]})")
                    # Valeurs sans code ni libellé : impossibles à attribuer.
                    report.orphans.append((table["id"], sum(text != "-" for text in cells[7:])))
                    continue
                if len(cells) != 7 + len(block.periods):
                    raise LoadError(f"{cells[0]} : {len(cells) - 7} valeurs pour "
                                    f"{len(block.periods)} périodes")
                full_code, label, unit, magnitude, source, kind, method = cells[:7]
                code, country = full_code[3:], full_code[0]
                if HEADINGS.get(block.country) != country:
                    raise LoadError(f"{full_code} : pays inconnu ou code d'un autre pays "
                                    f"(bloc {block.country!r})")
                meta = {"libelle": label, "unite": unit, "magnitude": magnitude, "source": source,
                        "type_serie": kind, "methode": method}
                known = indicators.setdefault(code, dict(meta))
                # Un champ vide ne contredit rien : le champ rempli est retenu, et c'est signalé.
                for name, value in meta.items():
                    if name in COMPLETABLE and bool(value) != bool(known[name]):
                        known[name] = known[name] or value
                        completed.add(code)
                if meta["libelle"] not in ("", known["libelle"]):
                    raise LoadError(f"{code} : deux libellés différents selon les tableaux ou les pays")
                if any(meta[name] not in ("", known[name]) for name in ("unite", "magnitude")):
                    raise LoadError(f"{code} : deux unités différentes selon les tableaux ou les pays")
                if (code, int(table["id"])) not in links:
                    rank += 1
                    links[code, int(table["id"])] = rank
                for period, text in zip(block.periods, cells[7:]):
                    value = parse_number(text, f"{full_code}, {period}")
                    if value is None:
                        continue
                    found += 1
                    key = (code, country, *parse_period(period))
                    if observations.setdefault(key, value) != value:
                        raise LoadError(f"{full_code}, {period} : {observations[key]} puis {value}")
            if not found:
                raise LoadError(f"tab_{table['id']}.html : aucune observation pour {block.country!r}")
            report.cells[table["id"]] += found
        check_request(table, blocks)
    report.completed = sorted(completed)
    return tables, indicators, observations, links


def display_unit(code: str, meta: dict, override: str) -> str:
    """Unité affichée avec la valeur. Jamais de valeur par défaut, jamais de conversion."""
    magnitude = MAGNITUDES.get(meta["magnitude"].lower())
    unit = override or UNITS.get((meta["unite"].lower(), magnitude))
    if magnitude is None or unit not in DISPLAY_UNITS:
        raise LoadError(f"{code} : unité inconnue ({meta['unite']!r}, {meta['magnitude']!r}, "
                        f"{override!r})")
    return unit


def complete_labels(indicators: dict, overrides: dict) -> None:
    """Donne à chaque code son libellé complet ; deux codes ne peuvent pas le partager."""
    owners = {}
    for code, meta in indicators.items():
        label = overrides.get(code, {}).get("libelle_complet") or meta["libelle"]
        meta["libelle_complet"] = label
        if not label:
            continue
        other = owners.setdefault(label.casefold(), code)
        if other != code:
            raise LoadError(f"même libellé complet pour {other} et {code} : {label!r}")


def apply_reserves(reserves: list[dict], indicators: dict, observations: dict,
                   report: Report) -> dict:
    """Motif d'exclusion de chaque observation visée par reserves.csv (D-057)."""
    reasons, by_code = {}, {}
    for key in observations:
        by_code.setdefault(key[0], []).append(key)
    for row in reserves:
        code, country = row["code"], row["pays"]
        first, last = int(row["annee_debut"]), int(row["annee_fin"])
        if code not in indicators:
            raise LoadError(f"reserves.csv : code inconnu {code}")
        if country != "*" and country not in COUNTRIES:
            raise LoadError(f"reserves.csv, {code} : pays inconnu {country!r}")
        if first > last:
            raise LoadError(f"reserves.csv, {code} : bornes inversées {first} > {last}")
        month = int(row["mois"]) if row["mois"] else None
        hits = [key for key in by_code.get(code, ())
                if country in ("*", key[1]) and first <= key[2] <= last
                and month in (None, key[3])]
        if not hits:
            raise LoadError(f"reserves.csv, {code} : la ligne ne vise aucune valeur")
        for key in hits:
            reasons.setdefault(key, row["motif"])  # deux réserves : le premier motif est gardé
        line = (code, country, first, last) + ((month,) if month else ())
        report.excluded[line] = report.excluded.get(line, 0) + len(hits)
    return reasons


def load(stats_dir: Path, output_dir: Path | None = None) -> Report:
    output_dir = output_dir or stats_dir
    report = Report()
    tables, indicators, observations, links = read_sources(stats_dir, report)
    overrides = {row["code"]: row for row in read_csv(stats_dir / "libelles.csv")}
    complete_labels(indicators, overrides)
    for code, meta in indicators.items():
        meta["affichage"] = display_unit(code, meta, overrides.get(code, {}).get("unite_affichee", ""))
        meta["magnitude"] = MAGNITUDES[meta["magnitude"].lower()]
    report.unlabelled = sorted(code for code, meta in indicators.items() if not meta["libelle_complet"])
    reasons = apply_reserves(read_csv(stats_dir / "reserves.csv"), indicators, observations, report)
    lines = [(COUNTRIES[country], code, indicators[code]["libelle_complet"], year, month, value,
              indicators[code]["affichage"])
             for (code, country, year, month), value in observations.items()
             if (code, country, year, month) not in reasons and code not in report.unlabelled]
    report.stats_rows = len(lines)
    # Bases reconstruites à neuf à côté, puis renommées : jamais de base à moitié écrite.
    full_path, stats_path = output_dir / "bceao.sqlite", output_dir / "stats.sqlite"
    full_tmp, stats_tmp = Path(f"{full_path}.tmp"), Path(f"{stats_path}.tmp")
    full_tmp.unlink(missing_ok=True)
    stats_tmp.unlink(missing_ok=True)
    full = sqlite3.connect(full_tmp)
    with full:
        full.executescript((Path(__file__).with_name("schema.sql")).read_text(encoding="utf-8"))
        full.executemany("INSERT INTO pays VALUES (?,?,?)",
                         [(code, name, code == UNION) for code, name in COUNTRIES.items()])
        full.executemany(
            "INSERT INTO tableau VALUES (:id,:code,:titre,:frequence,:url,:date_extraction,:sha256)",
            tables)
        full.executemany("INSERT INTO observation VALUES (?,?,?,?,?,?)",
                         [(*key, value, reasons.get(key)) for key, value in observations.items()])
        full.executemany(
            "INSERT INTO indicateur VALUES (:code,:libelle,:libelle_complet,:unite,:magnitude,"
            ":affichage,:source,:type_serie,:methode)",
            [{"code": code, **meta} for code, meta in indicators.items()])
        full.executemany("INSERT INTO indicateur_tableau VALUES (?,?,?)",
                         [(*key, rank) for key, rank in links.items()])
    full.close()
    connection = sqlite3.connect(stats_tmp)
    with connection:
        connection.execute("CREATE TABLE stats (pays, code, indicateur, annee, mois, valeur, unite)")
        connection.executemany("INSERT INTO stats VALUES (?,?,?,?,?,?,?)", lines)
    connection.close()
    os.replace(full_tmp, full_path)
    os.replace(stats_tmp, stats_path)
    return report


def main() -> None:
    report = load(STATS_DIR)
    print(f"cellules non vides par tableau : {report.cells}")
    print(f"lignes de stats : {report.stats_rows}")
    for (code, country, first, last, *month), count in report.excluded.items():
        print(f"exclues {code} {country} {first}-{last}{''.join(f' mois {m}' for m in month)} : {count}")
    print(f"séries sans libellé, hors de stats : {', '.join(report.unlabelled) or 'aucune'}")
    print(f"métadonnées vides chez un pays, complétées par un autre : "
          f"{', '.join(report.completed) or 'aucune'}")
    for table_id, count in report.orphans:
        print(f"ANOMALIE tableau {table_id} : ligne sans code, {count} valeurs ignorées")


if __name__ == "__main__":
    main()
