"""Petite base factice pour les tests des questions chiffrées : aucune valeur publiée."""
import sqlite3

COUNTRIES = {"B": "Bénin", "C": "Burkina Faso", "A": "Côte d'Ivoire", "S": "Guinée-Bissau",
             "D": "Mali", "H": "Niger", "K": "Sénégal", "T": "Togo", "Z": "UEMOA"}
STATES = [name for name in COUNTRIES.values() if name != "UEMOA"]
# code -> (libellé, unité)
SERIES = {
    "INFA0": ("Taux d'inflation en moyenne annuelle, indice global", "%"),
    "INFM0": ("Taux d'inflation en glissement annuel, mensuel, indice global", "%"),
    "INFALIM": ("Taux d'inflation en moyenne annuelle de la fonction alimentation", "%"),
    "PIBN": ("Produit intérieur brut (PIB), valeur nominale", "milliards de FCFA"),
    "PIBC": ("Produit intérieur brut (PIB), à prix constants", "milliards de FCFA"),
    "DEP": ("Nombre de déposants de la microfinance", "nombre"),
}
YEARS = range(2020, 2025)


def value(code, country, year, month=0):
    """Valeur factice, différente pour chaque série, pays et période."""
    return (list(SERIES).index(code) * 100000 + list(COUNTRIES).index(country) * 1000
            + (year - 2000) * 10 + month + 0.5)


def build(directory, synonyms=(), skip=(), reasons=None, extra=None, values=None):
    """Écrit stats.sqlite, bceao.sqlite et synonymes.csv ; `skip` : cellules (code, pays, année) absentes.
    `extra` : séries ajoutées ; `values` : (code, pays, année) -> valeur imposée."""
    reasons, values = reasons or {}, values or {}
    catalogue = {**SERIES, **(extra or {})}
    rows = []
    for code, (label, unit) in catalogue.items():
        months = range(1, 13) if code == "INFM0" else (0,)
        for letter, country in COUNTRIES.items():
            rows += [(country, code, label, year, month, values[code, letter, year] if (code, letter, year) in values
                      else value(code, letter, year, month) if code in SERIES else 1.0, unit)
                     for year in YEARS for month in months
                     if (code, letter, year) not in skip and (code, letter, year) not in reasons]
    with sqlite3.connect(directory / "stats.sqlite") as connection:
        connection.execute("CREATE TABLE stats (pays, code, indicateur, annee, mois, valeur, unite)")
        connection.executemany("INSERT INTO stats VALUES (?,?,?,?,?,?,?)", rows)
    with sqlite3.connect(directory / "bceao.sqlite") as connection:
        connection.executescript("""
            CREATE TABLE tableau (id INTEGER, titre, date_extraction);
            CREATE TABLE indicateur_tableau (indicateur, tableau);
            CREATE TABLE observation (indicateur, pays, annee, mois, motif);
            CREATE TABLE indicateur (code, type_serie, methode);
            INSERT INTO tableau VALUES (7, 'Tableau factice', '2026-01-02');
        """)
        connection.executemany("INSERT INTO indicateur_tableau VALUES (?, 7)", [(c,) for c in catalogue])
        connection.executemany("INSERT INTO indicateur VALUES (?, ?, ?)", [(c, "Flux", "") for c in catalogue])
        connection.executemany("INSERT INTO observation VALUES (?,?,?,0,?)",
                               [(*key, motif) for key, motif in reasons.items()])
    lines = ["terme,mots_ajoutes,note"] + [f"{term},{added}," for term, added in synonyms]
    (directory / "synonymes.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory
