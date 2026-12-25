"""Repérage des parties (préambule, dispositif, annexe) et des articles d'un texte.

Fonctions pures : elles reçoivent les pages déjà extraites (`src/ingest/extract.py`)
et ne lisent aucun fichier (D-014, points 5 et 6).
"""
import re
from dataclasses import dataclass

# En-tête d'article : en début de ligne, espaces ou tabulations facultatifs, puis
# « Article » ou « ARTICLE » (casse exacte : « article » ne convient pas), puis zéro ou
# plusieurs espaces/tabulations (« Article2 » est accepté), puis « premier », « 1er » ou
# un nombre.
_ARTICLE_RE = re.compile(r"^[ \t]*(?:Article|ARTICLE)[ \t]*(premier|1er|\d+)", re.MULTILINE)
# Début d'annexe : « ANNEXE » en majuscules en début de ligne (« Annexe » ne coupe rien).
_ANNEX_RE = re.compile(r"^[ \t]*ANNEXE", re.MULTILINE)
# Noms publics, pour les autres modules (découpage par disposition) ; les anciens restent.
ARTICLE_RE = _ARTICLE_RE
ANNEX_RE = _ANNEX_RE


@dataclass(frozen=True)
class Span:
    """Intervalle [start, end[ du texte concaténé, avec sa partie, son article et sa page."""

    start: int
    end: int
    part: str
    article: int | None
    page: int


def _article_number(token: str) -> int:
    return 1 if token in ("premier", "1er") else int(token)


def concatenate(pages: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    """Met les pages bout à bout ; rend le texte et, par page, (position de début, numéro).

    Une page qui ne finit pas par « \\n » reçoit un saut de ligne : sans lui, un en-tête
    situé en haut de la page suivante ne serait pas en début de ligne.
    """
    text = ""
    page_starts: list[tuple[int, int]] = []
    for p in pages:
        page_starts.append((len(text), p["page"]))
        text += p["text"]
        if not text.endswith("\n"):
            text += "\n"
    return text, page_starts


def locate_parts(pages: list[dict], with_page_starts: bool = False):
    """Concatène les pages et découpe le texte en intervalles contigus.

    Rend `(texte, intervalles)`, ou `(texte, intervalles, début des pages)` avec
    `with_page_starts=True` : le début des pages est celui de `concatenate`, sans la
    recalculer.
    """
    text, page_starts = concatenate(pages)

    def page_at(pos: int) -> int:
        return [pg for start, pg in page_starts if start <= pos][-1]

    headers = [(m.start(), _article_number(m.group(1))) for m in _ARTICLE_RE.finditer(text)]
    first = headers[0][0] if headers else len(text)
    annex_start = None
    if headers:
        annex = _ANNEX_RE.search(text, first)
        annex_start = annex.start() if annex else None
        # Les en-têtes situés dans l'annexe ne sont pas des articles du dispositif.
        if annex_start is not None:
            headers = [h for h in headers if h[0] < annex_start]
    body_end = annex_start if annex_start is not None else len(text)
    spans = []
    if first > 0:  # pas d'intervalle de longueur nulle (texte vide ou qui débute par un article)
        spans.append(Span(0, first, "préambule", None, page_at(0)))
    for i, (start, number) in enumerate(headers):
        end = headers[i + 1][0] if i + 1 < len(headers) else body_end
        spans.append(Span(start, end, "dispositif", number, page_at(start)))
    if annex_start is not None:
        spans.append(Span(annex_start, len(text), "annexe", None, page_at(annex_start)))
    return (text, spans, page_starts) if with_page_starts else (text, spans)


def check_articles(spans: list[Span], expected: int) -> list[str]:
    """Rapport lisible des écarts entre les articles repérés et 1..expected.

    Liste vide si les numéros sont exactement 1..expected. Sinon, une ligne par numéro
    manquant (avec la page où chercher : celle de l'article précédent), une ligne par
    numéro en double (avec les pages des occurrences), une ligne par numéro hors de
    1..expected (« inattendu »), une ligne par numéro plus petit que le précédent dans
    l'ordre du texte (« hors ordre ») et une ligne sur l'écart de nombre.
    """
    found = [s for s in spans if s.article is not None]
    report = []
    if len(found) != expected:
        report.append(f"écart : {len(found)} articles repérés, {expected} attendus")
    present = {s.article for s in found}
    for s in found:
        if not 1 <= s.article <= expected:
            report.append(f"inattendu : {s.article} (p. {s.page})")
    for prev, cur in zip(found, found[1:]):
        # Un numéro égal au précédent est déjà signalé comme « en double ».
        if cur.article < prev.article:
            report.append(f"hors ordre : {cur.article} après {prev.article} (p. {cur.page})")
    for n in range(1, expected + 1):
        if n in present:
            continue
        before = [s for s in found if s.article < n]
        where = f"après l'article {before[-1].article}, p. {before[-1].page}" if before else "au début"
        report.append(f"manquant : {n} (chercher {where})")
    for n in sorted(present):
        pages = [s.page for s in found if s.article == n]
        if len(pages) > 1:
            report.append(f"en double : {n} (" + ", ".join(f"p. {p}" for p in pages) + ")")
    return report
