"""Exécution d'une requête non fiable sur stats.sqlite : la garantie, même sans validate.py.

La base est ouverte en lecture seule et SQLite demande à `_authorize` avant chaque opération :
tout ce qui n'est pas explicitement permis est refusé.
"""
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


FUNCTIONS = {"avg", "max", "min", "sum", "count", "round", "abs"}
# SQLite recopie CTE et alias à chaque usage pendant qu'il prépare la requête, avant que le délai
# ou le contrôleur d'accès puissent agir : le coût croît comme un produit de leurs longueurs.
# On borne donc le texte avant de le donner à SQLite : longueur, nombre de jetons et de SELECT.
MAX_LENGTH = 1000
MAX_TOKENS = 100
MAX_SELECTS = 3
# Découpage comme SQLite : un commentaire ou un texte cité est un seul jeton (un guillemet placé
# dans un commentaire ne doit pas avaler la suite), puis mot ou nombre, puis chaque autre signe.
TOKEN = re.compile(r"""--[^\n]*|/\*.*?(?:\*/|\Z)|'(?:[^']|'')*'|"(?:[^"]|"")*"|\[[^\]]*\]|`(?:[^`]|``)*`"""
                   r"""|\w+|[^ \t\n\r\f]""", re.DOTALL)
# Erreurs de SQLite qui disent qu'une borne a arrêté la requête, et non qu'elle est mal écrite.
LIMIT_ERRORS = {sqlite3.SQLITE_INTERRUPT, sqlite3.SQLITE_TOOBIG}


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]


class QueryRefused(Exception):
    def __init__(self, motif: str, detail: str):
        super().__init__(f"{motif} : {detail}")
        self.motif, self.detail = motif, detail


def _authorize(action, arg1, arg2, database, source):
    # `source` est le nom de la CTE en cours : une CTE « stats » masquerait la vraie table.
    if (source or "").lower() == "stats":
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and arg1 == "stats":
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2.lower() in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _check_text(sql: str) -> None:
    """Bornes vérifiées avant que SQLite ne voie la requête."""
    if len(sql) > MAX_LENGTH:
        raise QueryRefused("requête interdite", f"plus de {MAX_LENGTH} caractères : simplifier")
    tokens = TOKEN.findall(sql)
    if len(tokens) > MAX_TOKENS:
        raise QueryRefused("requête interdite", f"plus de {MAX_TOKENS} jetons : simplifier")
    if sum(token.lower() in ("select", "values") for token in tokens) > MAX_SELECTS:
        raise QueryRefused("requête interdite", f"plus de {MAX_SELECTS} SELECT : simplifier")


def run_query(db_path, sql, *, max_rows=50, timeout_s=2.0) -> QueryResult:
    _check_text(sql)
    connection = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        tables_read, denied = set(), []

        def authorize(action, arg1, arg2, database, source):
            if action == sqlite3.SQLITE_READ:
                tables_read.add(arg1)
            verdict = _authorize(action, arg1, arg2, database, source)
            if verdict == sqlite3.SQLITE_DENY:
                denied.append(action)
            return verdict

        connection.set_authorizer(authorize)
        deadline = time.monotonic() + timeout_s
        # Rappelé toutes les 1000 instructions de SQLite ; une valeur vraie interrompt la requête.
        connection.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        cursor = connection.execute(sql)
        if "stats" not in tables_read:
            raise QueryRefused("requête interdite", "la requête ne lit pas la table stats")
        rows = cursor.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            raise QueryRefused("trop de lignes", f"plus de {max_rows} lignes : filtrer davantage")
        return QueryResult([column[0] for column in cursor.description], rows)
    except sqlite3.Error as error:
        forbidden = (denied or isinstance(error, sqlite3.ProgrammingError)
                     or getattr(error, "sqlite_errorcode", None) in LIMIT_ERRORS)
        motif = "requête interdite" if forbidden else "requête invalide"
        raise QueryRefused(motif, str(error)) from error
    finally:
        connection.close()
