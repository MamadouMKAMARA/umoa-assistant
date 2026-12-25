"""Lecture d'une page de tableau prédéfini d'EDEN (HTML encodé en ISO-8859-1).

La page est une donnée non fiable : on n'en lit que du texte, rien n'est exécuté.
"""
from dataclasses import dataclass, field
from html.parser import HTMLParser


# Les 7 colonnes de métadonnées, exactes et dans l'ordre ; les périodes suivent.
HEADERS = ["CODE", "LIBELLE", "UNITE DE MESURE", "MAGNITUDE", "SOURCE", "TYPE SERIE",
           "METHODE OBSERVATION"]


class PageError(Exception):
    """Page abîmée ou d'une forme inattendue."""


@dataclass
class Table:
    """Tableau de données d'un pays."""

    country: str  # titre du bloc, tel qu'écrit dans la page
    periods: list[str] | None = None
    # Par ligne : code, libellé, unité, magnitude, source, type, méthode, puis les valeurs.
    rows: list[list[str]] = field(default_factory=list)


class _Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.country = [], ""
        self.table = self.heading = self.cell = self.cells = None

    def handle_starttag(self, tag, attrs):
        if tag == "h2":
            self.heading = ""
        elif self.table is None:
            if tag == "table" and dict(attrs).get("class") == "TauxDirectorTable":
                self.table = Table(self.country)
        elif tag in ("table", "tr") and self.cells is not None:
            raise PageError(f"<{tag}> dans une ligne non fermée ({self.table.country})")
        elif tag == "tr":
            self.cells = []
        elif tag in ("td", "th"):
            if self.cells is None:
                raise PageError(f"cellule hors d'une ligne ({self.table.country})")
            self.cell = ""

    def handle_data(self, data):
        if self.heading is not None:
            self.heading += data
        elif self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag == "h2" and self.heading is not None:
            self.country, self.heading = self.heading.strip(), None
        elif self.table is None:
            return
        elif tag in ("td", "th") and self.cell is not None:
            self.cells.append(self.cell.strip())
            self.cell = None
        elif tag == "tr" and self.cells is not None:
            self._end_row()
        elif tag == "table":
            if self.cells is not None or self.table.periods is None:
                raise PageError(f"tableau incomplet ({self.table.country})")
            self.tables.append(self.table)
            self.table = None

    def _end_row(self):
        if self.table.periods is None:
            if self.cells[:7] != HEADERS:
                raise PageError(f"en-têtes inattendus ({self.table.country}) : {self.cells[:7]}")
            self.table.periods = self.cells[7:]
        elif self.cells:
            self.table.rows.append(self.cells)
        self.cells = None


def parse_page(body: bytes) -> list[Table]:
    if not body.rstrip().endswith(b"</html>"):
        raise PageError("page coupée : pas de </html> final")
    parser = _Parser()
    parser.feed(body.decode("latin-1"))
    parser.close()
    if parser.table is not None:
        raise PageError("tableau jamais fermé")
    return parser.tables
