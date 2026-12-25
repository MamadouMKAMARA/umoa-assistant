"""Fixtures de la phase 4 : de petites pages à la forme d'EDEN, écrites à la main.

Les codes et les valeurs viennent des bruts EDEN du 25 décembre 2026 (tableaux 21 et 39).
"""
import csv
import hashlib
import re
from pathlib import Path

LETTERS = {"BENIN": "B", "BURKINA FASO": "C", "COTE D'IVOIRE": "A", "GUINEE BISSAU": "S",
           "MALI": "D", "NIGER": "H", "SENEGAL": "K", "TOGO": "T", "UEMOA": "Z",
           "ENSEMBLE UMOA": "Z"}
MONTHS = ["JAN", "FEV", "MAR", "AVR", "MAI", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

CODE_HEADERS = ["CODE", "LIBELLE", "UNITE DE MESURE", "MAGNITUDE", "SOURCE", "TYPE SERIE",
                "METHODE OBSERVATION"]


def series(code="KKKSR3072A0BP", values=("5,900",), label="Taux d'inflation moyen annuel (IPC) (en %)",
           unit="Pourcentage", magnitude="Aucune"):
    return [code, label, unit, magnitude, "BCEAO", "Ratio", "Moyenne", *values]


def block(country, rows, periods=("2023",)):
    head = "".join(f'<th class="entetetableau">{t}</th>' for t in [*CODE_HEADERS, *periods])
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return (f'<table><tr><td class="titreprincipalGauche"><h2>{country}</h2></td></tr><tr><td>'
            f'<table class="TauxDirectorTable"><thead><tr>{head}</tr></thead><tbody>{body}</tbody>'
            "</table></td></tr></table>")


def write_csv(path: Path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def request_params(body: str) -> str:
    """Les `parametres` du manifeste qui correspondent à la page (pays et bornes)."""
    countries = ";".join(dict.fromkeys(
        LETTERS[name] for name in re.findall(r"<h2>([^<]*)</h2>", body) if name in LETTERS))
    periods = re.findall(r">([A-Z]{3})?([0-9]{4})</th>", body)
    (first_month, first), (last_month, last) = periods[0], periods[-1]
    if not first_month:
        return f"A*{countries}*{first}*{last}*1*l"
    return (f"M*{countries}*{MONTHS.index(first_month) + 1};{first}*"
            f"{MONTHS.index(last_month) + 1};{last}*1*l")


def stats_dir(root: Path, pages: dict, libelles=(), reserves=(), params=None) -> Path:
    """Dossier `corpus/stats` miniature : `pages` associe un numéro de tableau à ses blocs."""
    (root / "raw").mkdir(parents=True, exist_ok=True)
    manifest = []
    for table_id, blocks in pages.items():
        body = ("<html><body><h2>TITRE</h2>" + "".join(blocks) + "</body></html>").encode("latin-1")
        (root / "raw" / f"tab_{table_id}.html").write_bytes(body)
        manifest.append([table_id, f"T{table_id}", f"Tableau {table_id}", "annuelle",
                         "https://edenpub.bceao.int/rapportPredefini.php",
                         params or request_params(body.decode("latin-1")), "2026-12-25",
                         len(body), hashlib.sha256(body).hexdigest()])
    write_csv(root / "manifeste.csv", ["id", "code", "titre", "frequence", "url", "parametres",
                                       "date_extraction", "octets", "sha256"], manifest)
    write_csv(root / "libelles.csv", ["code", "libelle_complet", "unite_affichee", "preuve"], libelles)
    write_csv(root / "reserves.csv", ["code", "pays", "annee_debut", "annee_fin", "mois", "motif"], reserves)
    return root
