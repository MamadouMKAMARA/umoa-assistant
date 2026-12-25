"""Question non comprise : proposer des séries par le sens, sans aucun chiffre (D-061).

Usage : `python -m src.stats.propose --build` calcule les vecteurs des libellés (à refaire si les
libellés changent). Sans ces vecteurs, les propositions viennent de la recherche par mots.
"""
import argparse
import hashlib
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from src.retrieval.index import EMBEDDING_MODEL, ollama_embed
from src.stats.download import STATS_DIR
from src.stats.control import summable
from src.stats.link import MONTHS_WRITTEN, STATES, UNION, Intent, link, ranked
from src.stats.match import content, plain, series, synonyms

VECTORS = "vecteurs_libelles.npz"  # à côté de la base, hors Git
BATCH = 32
REBUILD = "`python -m src.stats.propose --build`"
MAX_PROPOSALS = 5


@dataclass(frozen=True)
class Proposal:
    code: str
    libelle: str
    question: str  # « libellé : pays, période », forme que `link` sait relire


def _warn(message: str) -> None:
    print(f"Propositions : {message} ; recherche par mots à la place.", file=sys.stderr)


def _fingerprint(pool) -> str:
    """Change dès qu'un libellé, un code ou le modèle d'embedding change."""
    text = "\n".join([EMBEDDING_MODEL, *(f"{c.code}|{c.libelle}" for c in pool)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unit(vectors) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build_vectors(stats_dir, embed) -> Path:
    pool = series(stats_dir)
    labels = [c.libelle for c in pool]
    vectors = np.vstack([embed(labels[i : i + BATCH]) for i in range(0, len(labels), BATCH)])
    path = Path(stats_dir) / VECTORS
    np.savez(path, codes=np.array([c.code for c in pool]), vectors=_unit(vectors), empreinte=_fingerprint(pool))
    return path


def load_vectors(stats_dir) -> tuple[list[str], np.ndarray] | None:
    """(codes, vecteurs normés), ou None avec un message si le fichier manque ou est périmé."""
    path = Path(stats_dir) / VECTORS
    if not path.exists():
        _warn(f"vecteurs absents, à construire par {REBUILD}")
        return None
    try:
        with np.load(path) as stored:
            if str(stored["empreinte"]) != _fingerprint(series(stats_dir)):
                _warn(f"les libellés ont changé, reconstruire par {REBUILD}")
                return None
            return [str(code) for code in stored["codes"]], stored["vectors"]
    except (OSError, ValueError, KeyError):
        _warn(f"fichier de vecteurs illisible, reconstruire par {REBUILD}")
        return None


def _joined(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} et {items[-1]}"


def _periods(intent: Intent) -> str:
    """Les périodes comprises, ou « dernière année disponible »."""
    if intent.depuis:
        return f"depuis {intent.depuis}"
    if not intent.periodes:
        return "dernière année disponible"
    monthly = any(month for _, month in intent.periodes)
    numbers = [year * 12 + month - 1 if month else year for year, month in intent.periodes]
    written = [f"{MONTHS_WRITTEN[month - 1]} {year}" if monthly else str(year) for year, month in intent.periodes]
    if len(written) > 2 and numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f"de {written[0]} à {written[-1]}"
    return _joined(written)


def _places(intent: Intent) -> str:
    states = intent.pays == STATES
    if intent.operation == "classement" and intent.n < len(intent.pays):
        which = f"les {intent.n} premiers pays"
        return which if states else f"{which}, {_joined(intent.pays)}"
    return "par pays" if states else _joined(intent.pays)


def reformulate(label: str, intent: Intent) -> str:
    """La question complète, dans la forme que `link` relit : ce qui a été compris, rien d'autre."""
    way = "le plus élevé" if intent.sens == "desc" else "le plus faible"
    operation = {"extremum": way, "classement": f"classement, {way}", "somme": "somme",
                 "moyenne": "moyenne simple", "ecart": "écart"}.get(intent.operation)
    return f"{label} : " + ", ".join(filter(None, [_places(intent), _periods(intent), operation]))


def _candidates(intent: Intent, pool: list) -> list:
    """Une seule des séries jumelles, selon la période demandée ; jamais une fréquence sans données."""
    if any(month for _, month in intent.periodes):
        return [c for c in pool if c.mensuelle]
    return [c for c in pool if not (c.mensuelle and (c.jumelle or intent.periodes))]


def _by_meaning(intent: Intent, embed, stats_dir) -> list[str] | None:
    """Les codes du plus proche au moins proche, ou None si le calcul du sens est impossible."""
    stored = embed and load_vectors(stats_dir)
    if not stored:
        return None
    codes, vectors = stored
    try:
        scores = vectors @ _unit(embed([intent.reste]))[0]
    except Exception as error:  # Ollama arrêté ou modèle absent : le refus doit quand même s'afficher
        _warn(f"calcul du sens impossible ({error})")
        return None
    return [codes[i] for i in np.argsort(-scores, kind="stable")]


def _by_words(intent: Intent, pool: list, stats_dir) -> list[str]:
    """Repli sans vecteurs : BM25 sur les mots de la question et leurs synonymes."""
    asked = content(intent.reste)
    for _, added in synonyms(plain(intent.reste).split(), stats_dir):
        asked |= added
    return [c.code for c in ranked(pool, asked, len(pool))]


def _as_asked(intent: Intent) -> Intent:
    """L'Union mêlée à des États dans un total ou un classement n'est pas comprise : elle est retirée."""
    if intent.operation in ("somme", "moyenne", "classement") and len(intent.pays) > 1:
        return replace(intent, pays=[name for name in intent.pays if name != UNION])
    return intent


def _read_back(serie, intent: Intent, stats_dir) -> str | None:
    """La question reformulée, seulement si `link` y relit la même série, les mêmes pays et le reste."""
    question = reformulate(serie.libelle, intent)
    back = link(question, stats_dir)

    def reading(i):
        return (sorted(i.pays), i.periodes, i.depuis, i.derniere or not (i.periodes or i.depuis),
                i.operation, i.sens, i.n)

    same = not back.refus and [c.code for c in back.candidats] == [serie.code]
    return question if same and reading(back) == reading(intent) else None


def proposable(intent: Intent) -> bool:
    """Faux si la question reformulée perdrait une exclusion, une borne, un lieu ou le signe d'un solde."""
    ranking_a_sign = (intent.deficit or intent.excedent) and intent.operation in ("extremum", "classement")
    return not (intent.sans_proposition or ranking_a_sign)


def propose(question: str, embed=None, stats_dir=STATS_DIR) -> list[Proposal]:
    """Au plus 5 séries proches de la question, chacune écrite comme une question complète."""
    intent = link(question, stats_dir)
    if not proposable(intent):
        return []
    intent = _as_asked(intent)
    pool = {c.code: c for c in _candidates(intent, series(stats_dir))
            if not (intent.operation == "somme" and not summable(c, stats_dir))}  # seuls les flux s'additionnent
    nearest = _by_meaning(intent, embed, stats_dir) or _by_words(intent, list(pool.values()), stats_dir)
    found = []
    for code in nearest:
        if len(found) == MAX_PROPOSALS:
            break
        if code in pool and (asked := _read_back(pool[code], intent, stats_dir)):
            found.append(Proposal(code, pool[code].libelle, asked))
    return found


def main(argv=None, embed=None, stats_dir=STATS_DIR) -> None:
    parser = argparse.ArgumentParser(description="Vecteurs des libellés pour les propositions.")
    parser.add_argument("--build", action="store_true", required=True, help="calcule et écrit les vecteurs")
    parser.parse_args(argv)
    print(f"Vecteurs écrits dans {build_vectors(stats_dir, embed or ollama_embed(EMBEDDING_MODEL))}")


if __name__ == "__main__":
    main()
