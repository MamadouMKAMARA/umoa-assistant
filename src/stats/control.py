"""Contrôle par les données (D-056) : le code relit les valeurs de la question et refait le calcul.

La requête du LLM ne sert qu'à deux choses : désigner la série (son code) et montrer qu'elle a
compris la question. Chaque nombre qu'elle rend doit être égal à une valeur relue ici, ou au calcul
refait ici. Le texte de la réponse est composé depuis les valeurs relues, jamais depuis la requête.
"""
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp

from src.stats.execute import QueryRefused, QueryResult
from src.stats.load import COUNTRIES
from src.stats.link import Intent, periods_for
from src.stats.match import Candidate, plain, problems

LETTERS = {name: letter for letter, name in COUNTRIES.items()}
CONTEXT = ("pays", "code", "indicateur", "annee", "mois", "unite")  # colonnes qui décrivent la valeur
TOLERANCE = 1e-6
RATES = ("%", "points de pourcentage")  # unités qu'on n'additionne pas


@dataclass(frozen=True)
class Checked:
    serie: Candidate
    cells: list[tuple[str, int, int, float]]  # valeurs relues : pays, année, mois, valeur
    calcul: str | None = None  # « moyenne », « somme » ou « écart »
    total: float | None = None  # résultat du calcul


def codes_used(sql: str) -> set[str]:
    """Les codes de série comparés à la colonne `code` dans la requête."""
    codes = set()
    for node in sqlglot.parse_one(sql, read="sqlite").find_all(exp.EQ, exp.In):
        sides = [node.this, *(node.expressions if isinstance(node, exp.In) else [node.expression])]
        if any(isinstance(side, exp.Column) and side.name.lower() == "code" for side in sides):
            codes.update(side.this for side in sides if isinstance(side, exp.Literal))
    return codes


def _incoherent(detail: str):
    raise QueryRefused("requête incohérente", detail)


def _same(a, b) -> bool:
    return isinstance(a, int | float) and math.isclose(a, b, rel_tol=0, abs_tol=TOLERANCE)


def summable(serie: Candidate, stats_dir) -> bool:
    """Seuls les flux s'additionnent : ni taux, ni cours, ni densité, ni encours ou autre niveau."""
    if serie.unite in RATES or serie.unite.startswith(("FCFA pour", "points de service")):
        return False
    path = Path(stats_dir).resolve() / "bceao.sqlite"
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT type_serie, methode FROM indicateur WHERE code=?", (serie.code,)).fetchone()
    finally:
        connection.close()
    if not row:
        return False
    kind, method = (plain(text) for text in row)
    return not (kind.startswith("stock") or method.startswith("moyenne") or "fin de periode" in method)


def _without_figures(reason: str) -> str:
    """Le motif d'exclusion cite des valeurs fausses : elles sont retirées du refus (les années restent)."""
    reason = re.sub(r"\s*\([^()]*\d[^()]*\)", "", reason)
    return re.sub(r"(?<![\w,])(?!(?:19|20)\d\d(?![\d,]))\d+(?:[ \u202f]\d{3})*(?:,\d+)?(?: ?%)?", "…", reason)


def ranges(periods) -> str:
    """« 2000-2004, 2006 » pour des années ; « 2024-01 à 2024-03 » pour des mois."""
    numbers = sorted({year * 12 + month - 1 if month else year for year, month in periods})
    monthly = any(month for _, month in periods)

    def label(index):
        return f"{index // 12}-{index % 12 + 1:02d}" if monthly else str(index)

    groups = []
    for index in numbers:
        if groups and index == groups[-1][1] + 1:
            groups[-1][1] = index
        else:
            groups.append([index, index])
    separator = " à " if monthly else "-"
    return ", ".join(label(a) if a == b else f"{label(a)}{separator}{label(b)}" for a, b in groups) or "aucune"


def _motif(stats_dir, code, pays, year, month) -> str | None:
    """Pourquoi la valeur a été exclue (D-057), lu dans la base complète."""
    path = Path(stats_dir).resolve() / "bceao.sqlite"
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT motif FROM observation WHERE indicateur=? AND pays=? AND annee=? "
                                 "AND mois=?", (code, LETTERS[pays], year, month)).fetchone()
    finally:
        connection.close()
    return row and row[0]


def reread(intent: Intent, code: str, stats_dir) -> list[tuple[str, int, int, float]]:
    """Toutes les valeurs demandées, dans l'ordre pays puis période ; refus s'il en manque une."""
    path = Path(stats_dir).resolve() / "stats.sqlite"
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        values = {(pays, year, month): value for pays, year, month, value in connection.execute(
            "SELECT pays, annee, mois, valeur FROM stats WHERE code=?", (code,))}
    finally:
        connection.close()
    periods = periods_for(intent, code, stats_dir)
    wanted = [(pays, year, month) for pays in intent.pays for year, month in periods]
    missing = [key for key in wanted if values.get(key) is None]
    if missing or not wanted:
        parts = []
        for pays, year, month in missing[:5]:
            when = f"{year}-{month:02d}" if month else str(year)
            available = ranges([(y, m) for p, y, m in values if p == pays])
            reason = _motif(stats_dir, code, pays, year, month)
            parts.append(f"{pays} {when} (disponible : {available})"
                         + (f" ; valeur écartée : {_without_figures(reason)}" if reason else ""))
        raise QueryRefused("donnée absente", " ; ".join(parts) or "aucune période disponible")
    return [(*key, values[key]) for key in wanted]


def sign(intent: Intent) -> int:
    """-1 si la question demande un déficit, 1 un excédent, 0 sinon."""
    return -1 if intent.deficit else 1 if intent.excedent else 0


def _signed(intent: Intent, cells: list) -> list:
    """Un classement de déficits ne retient que les soldes négatifs (d'excédents : positifs)."""
    if not sign(intent):
        return cells
    kept = [cell for cell in cells if cell[3] * sign(intent) > 0]
    if not kept:
        name, side = ("déficit", "positif") if intent.deficit else ("excédent", "négatif")
        raise QueryRefused("donnée absente", f"aucun {name} : chaque solde demandé est {side} ou nul")
    return kept if intent.operation in ("extremum", "classement") else cells


def _expected(intent: Intent, cells: list, negative: bool = False) -> tuple[list, str | None, float | None]:
    """(valeurs attendues, calcul, résultat du calcul) selon l'opération lue dans la question.

    `negative` : série écrite en négatif, classée et comparée sur la grandeur."""
    values = [cell[3] for cell in cells]
    if intent.operation in ("extremum", "classement"):
        ranked = sorted(cells, key=lambda cell: cell[3], reverse=(intent.sens == "desc") != negative)
        if intent.n < len(ranked) and _same(ranked[intent.n - 1][3], ranked[intent.n][3]):
            _incoherent(f"ex aequo au rang {intent.n} : la question ne permet pas de départager")
        return ranked[:intent.n], None, None
    if intent.operation == "moyenne":
        return cells, "moyenne", sum(values) / len(values)
    if intent.operation == "somme":
        return cells, "somme", sum(values)
    if intent.operation == "ecart":  # dernière période moins première ; entre pays : premier moins second
        first, last = cells
        difference = last[3] - first[3] if first[0] == last[0] else first[3] - last[3]
        return cells, "écart", -difference if negative else difference
    return cells, None, None


def control(intent: Intent, codes: set[str], result: QueryResult, stats_dir) -> Checked:
    """Les valeurs vérifiées, ou `QueryRefused` (« requête incohérente », « donnée absente »)."""
    candidates = {candidate.code: candidate for candidate in intent.candidats}
    if len(codes) != 1 or not codes <= set(candidates):
        _incoherent("la requête doit lire une seule série, choisie parmi les candidates")
    serie = candidates[next(iter(codes))]
    if found := problems(intent, serie):  # le choix du modèle est confronté aux mots de la question
        raise QueryRefused("question non comprise", f"« {serie.libelle} » ne répond pas : {', '.join(found)}")
    if intent.operation == "somme" and not summable(serie, stats_dir):
        raise QueryRefused("question non comprise", "on n'additionne pas des taux, des cours ni des encours")
    if serie.signe == "convention" and intent.operation in ("extremum", "classement", "ecart"):
        raise QueryRefused("donnée absente", f"pas de maximum, de classement ni d'écart sur « {serie.libelle} » : "
                           "la série change de signe dans la source et le sens d'une valeur négative dépend "
                           "d'une convention")
    cells = _signed(intent, reread(intent, serie.code, stats_dir))
    expected, calcul, total = _expected(intent, cells, serie.signe == "negatif")
    names = [name.lower() for name in result.columns]
    value_columns = [i for i, name in enumerate(names) if name not in CONTEXT]
    if len(value_columns) != 1:
        _incoherent("la requête doit rendre une seule colonne de valeur, nommée autrement que les autres colonnes")
    number = value_columns[0]
    if len(result.rows) != (1 if calcul else len(expected)):
        _incoherent(f"{len(result.rows)} lignes rendues, {1 if calcul else len(expected)} attendues")
    fixed = {"code": serie.code, "indicateur": serie.libelle, "unite": serie.unite}
    positions = {"pays": 0, "annee": 1, "mois": 2}
    remaining = list(expected)
    for rank, row in enumerate(result.rows):
        returned = dict(zip(names, row))
        if any(returned[name] != fixed[name] for name in fixed if name in returned):
            _incoherent("une ligne nomme une autre série ou une autre unité")
        if calcul:
            if not _same(row[number], total):
                _incoherent(f"nombre rendu différent du calcul refait ({calcul})")
            for name, index in positions.items():
                if name in returned and {cell[index] for cell in expected} != {returned[name]}:
                    _incoherent(f"colonne {name} sans rapport avec le calcul demandé")
            continue
        pool = remaining[:1] if intent.operation == "classement" else remaining
        match = next((cell for cell in pool if _same(row[number], cell[3]) and all(
            returned[name] == cell[index] for name, index in positions.items() if name in returned)), None)
        if match is None:
            _incoherent(f"ligne {rank + 1} : valeur, pays ou période différents de ce que la base donne")
        remaining.remove(match)
    return Checked(serie, expected, calcul, total)
