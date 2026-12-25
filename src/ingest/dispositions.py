"""Découpage d'un texte par disposition : articles, annexes, préambule (ticket 03, D-015).

Point d'entrée unique et pur : `structure_text(pages, inventory_row)`. Il ne lit aucun
fichier ; il réutilise le repérage des parties et des articles de `structure.py`.

Limites connues :
- Annexes : toute ligne qui commence par « ANNEXE » après l'article premier ouvre une
  annexe. Une ligne « ANNEXE 1 (suite) » à l'intérieur d'une annexe en crée donc une de
  trop, et un « ANNEXE » en majuscules en début de ligne dans le corps d'un article coupe
  cet article.
- Intitulés : voir `_article_title`.
- Définitions (ticket 04) : l'article dont l'intitulé vaut exactement « Définitions » est
  découpé en un chapeau (`art-N`) et une disposition par définition (`art-N:def-M`). Les
  numéros sont ceux du texte (« 12. », « 1 O. » lu 10) ; à défaut, chaque ligne qui commence
  par un tiret ouvre une définition, numérotée par ordre d'apparition (`numero_attribue`).
  Un texte dont l'intitulé diffère (« Définitions » avec un complément) n'est pas découpé ;
  un numéro de définition perdu par l'OCR ou un « 12. » en début de ligne dans le corps
  d'une définition fausserait la suite : le contrôle de continuité le signale, mais ne
  détecte pas un manque après la dernière définition. Le premier trou seul est rapporté.
  Cas silencieux (audit du 2026-11-09, sans effet sur le corpus actuel) : une ligne « 1. »
  dans un article à tirets fait passer tout l'article en mode numéroté ; un tiret de liste
  dans une définition à tirets crée une fausse définition ; un intitulé « Définitions »
  prolongé par une ligne en minuscule (« au sens de la loi : ») n'est pas reconnu.
"""
import hashlib
import re
from dataclasses import dataclass

from src.ingest.chunking import pages_covered, text_metadata
from src.ingest.structure import ANNEX_RE, ARTICLE_RE, check_articles, locate_parts

# Séparateur entre le numéro et l'intitulé : « . - », « : », « ; » (avec espaces autour).
_SEPARATOR_RE = re.compile(r"^[\s.:;\-–—]+")
# Une ligne de corps courte et en minuscule, qui prolonge l'intitulé (ex. « financières »).
# Seuil : sur les 62 prolongements réels du corpus, le plus long fait 70 caractères
# (LBC-01 art. 123) ; la seule première ligne de corps en minuscule (LBC-04 art. 23,
# « l'institution financière assure une vigilance constante… ») en fait 105. 90 est entre
# les deux ; la marge est étroite et vient de ces seules données.
_CONTINUATION_MAX = 90
_MAX_CONTINUATION_LINES = 2
# Article de définitions (choix C du ticket 04) : intitulé exactement « Définitions ».
_DEFINITIONS_TITLE = "Définitions"
# Numéro de définition en début de ligne : 1 ou 2 chiffres, ou « 1 O » (le zéro lu comme la
# lettre O par l'OCR, ex. « 1 O. » pour 10), puis un point qui n'est pas suivi d'un chiffre.
_DEFINITION_NUMBER_RE = re.compile(r"^(\d{1,2}|\d ?O) ?\.(?!\d)", re.MULTILINE)
# Textes sans numéros (LBC-05, art. 1) : chaque définition commence par un tiret en début de ligne.
_DEFINITION_DASH_RE = re.compile(r"^[–-]", re.MULTILINE)
# Une énumération « a) », « b) »… commence par une minuscule sans prolonger l'intitulé.
_LIST_MARKER_RE = re.compile(r"^\(?[a-z0-9]{1,3}[).]\s")


@dataclass(frozen=True)
class StructureResult:
    """Dispositions, chunks et rapport de contrôle d'un texte."""

    dispositions: list[dict]
    chunks: list[dict]
    report: list[str]


def _is_continuation(line: str) -> bool:
    """Vrai si `line` (sans espaces de bord) prolonge l'intitulé qui précède."""
    return (
        bool(line)
        and line[0].islower()
        and len(line) < _CONTINUATION_MAX
        and not _LIST_MARKER_RE.match(line)
    )


def _article_title(text: str, start: int) -> str:
    """Intitulé de l'article dont l'en-tête commence à `start`.

    Cas, dans l'ordre : (1) du texte sur la ligne de l'en-tête après le numéro et son
    séparateur ; (2) sinon la ligne suivante, dont un « : » initial est retiré. Les lignes
    qui suivent sont recollées avec une espace tant qu'elles commencent par une minuscule
    et font moins de 90 caractères, dans la limite de 2 lignes.

    Limites connues : (a) une ligne de corps courte qui commence par une minuscule est prise
    pour la suite de l'intitulé (une règle sur la longueur et la casse ne peut pas
    distinguer les deux) ; (b) un intitulé dont la suite commence par une majuscule ou un
    chiffre est tronqué ; (c) un numéro de page OCR placé entre l'en-tête et l'intitulé
    est pris pour l'intitulé, et une ligne vide l'interrompt.
    """
    header = ARTICLE_RE.match(text, start)
    lines = text[header.end() : header.end() + 1000].split("\n")
    index = 0
    title = _SEPARATOR_RE.sub("", lines[0]).strip()
    if not title and len(lines) > 1:
        index = 1
        title = _SEPARATOR_RE.sub("", lines[1]).strip()
    if not title:
        return ""
    parts = [title]
    for line in lines[index + 1 : index + 1 + _MAX_CONTINUATION_LINES]:
        line = line.strip()
        if not _is_continuation(line):
            break
        parts.append(line)
    return " ".join(parts)


def _definition_term(text: str) -> str:
    """Terme d'une définition : de l'ouverture au premier « : », blancs normalisés.

    `text` commence juste après le numéro (ou le tiret). Les retours à la ligne internes et
    les espaces insécables deviennent une espace ; sans « : », le terme est la première ligne.
    """
    head, colon, _ = text.partition(":")
    if not colon:
        head = text.strip().split("\n")[0]
    return " ".join(head.split())


def _split_definitions(text: str, article: dict, make) -> tuple[list[dict], list[str]]:
    """Découpe l'article de définitions en chapeau + une disposition par définition.

    `make(unit_id, start, end, **champs)` fabrique une disposition. Les numéros du texte
    (« 12. ») servent d'identifiants ; à défaut, les tirets sont numérotés par ordre
    d'apparition (`numero_attribue` vrai). Rend les dispositions et le rapport.
    """
    start, end = article["start"], article["end"]
    n = article["article"]
    numbered = list(_DEFINITION_NUMBER_RE.finditer(text, start, end))
    attributed = not numbered
    markers = numbered or list(_DEFINITION_DASH_RE.finditer(text, start, end))
    if not markers:
        return [article], [f"article {n} (Définitions) : aucune définition repérée"]
    problems = []
    result = [make(article["unit_id"], start, markers[0].start(), **_inherit(article))]
    for k, marker in enumerate(markers, start=1):
        number = k if attributed else int(marker.group(1).replace(" ", "").replace("O", "0"))
        if number != k and not problems:
            problems.append(
                f"article {n} (Définitions) : numéro manquant : {k} (trouvé {number} à sa place)"
            )
        stop = markers[k].start() if k < len(markers) else end
        result.append(make(
            f"{article['unit_id']}:def-{number}", marker.start(), stop, **_inherit(article),
            terme=_definition_term(text[marker.end() : stop]), numero_attribue=attributed,
        ))  # fmt: skip
    return result, problems


def _inherit(article: dict) -> dict:
    """Champs qu'une définition reprend de son article."""
    return {k: article[k] for k in ("texte_id", "partie", "article", "citable", "intitule")}


def _chunk(disposition: dict, inventory_row: dict) -> dict:
    """Le chunk unique `unit_id#1` d'une disposition (D-015).

    `terme` vient de la disposition : le terme d'une définition, nul ailleurs (ticket 04).
    `numero_attribue` reste sur la disposition : le chunk garde ses champs convenus.
    """
    article = disposition["article"]
    return {
        "chunk_id": f"{disposition['unit_id']}#1",
        "unit_id": disposition["unit_id"],
        "content_sha": hashlib.sha256(disposition["texte"].encode("utf-8")).hexdigest(),
        "texte_id": disposition["texte_id"],
        "terme": disposition["terme"],
        "citable": disposition["citable"],
        "articles": [] if article is None else [article],
        "parties": [disposition["partie"]],
        "pages": disposition["pages"],
        "chemin": "",
        "renvois": [],
        "texte": disposition["texte"],
        "start": disposition["start"],
        "end": disposition["end"],
        **text_metadata(inventory_row),
    }


def structure_text(pages: list[dict], inventory_row: dict) -> StructureResult:
    """Pages + ligne d'inventaire -> dispositions, chunks et rapport de contrôle.

    Les dispositions se suivent sans trou ni recouvrement et redonnent le texte concaténé.
    Si le nombre d'articles repérés diffère de `nb_articles`, le rapport n'est pas vide et
    aucun chunk n'est rendu : le texte ne doit pas être indexé.
    """
    texte_id = inventory_row["id"]
    text, spans, page_starts = locate_parts(pages, with_page_starts=True)
    # (unit_id, partie, article, début, citable, intitulé) dans l'ordre du texte.
    found = []
    for s in spans:
        if s.part == "préambule":
            # Le préambule n'est pas citable (D-015) : les visas ne sont pas une règle.
            found.append((f"{texte_id}:preambule", s.part, None, s.start, False, ""))
        elif s.article is not None:
            found.append((f"{texte_id}:art-{s.article}", s.part, s.article, s.start, True,
                          _article_title(text, s.start)))  # fmt: skip
        elif s.part == "annexe":
            # Le repérage de la phase 1 rend une seule annexe, de la première à la fin.
            starts = [s.start + m.start() for m in ANNEX_RE.finditer(text[s.start : s.end])]
            for k, start in enumerate(starts, start=1):
                found.append((f"{texte_id}:annexe-{k}", s.part, None, start, True, ""))
    # Chaque disposition court jusqu'au début de la suivante : aucun trou, aucun recouvrement.
    ends = [f[3] for f in found[1:]] + [len(text)]

    def make(unit_id, start, end, *, texte_id, partie, article, citable, intitule,
             terme=None, numero_attribue=False):
        return {
            "unit_id": unit_id, "texte_id": texte_id, "partie": partie, "article": article,
            "terme": terme, "citable": citable, "intitule": intitule,
            "numero_attribue": numero_attribue, "start": start, "end": end,
            "texte": text[start:end], "pages": pages_covered(page_starts, len(text), start, end),
        }  # fmt: skip

    dispositions = []
    report = check_articles(spans, int(inventory_row["nb_articles"]))
    for (unit_id, part, article, start, citable, title), end in zip(found, ends):
        disposition = make(unit_id, start, end, texte_id=texte_id, partie=part, article=article,
                           citable=citable, intitule=title)  # fmt: skip
        if title == _DEFINITIONS_TITLE:
            parts, problems = _split_definitions(text, disposition, make)
            dispositions += parts
            report += problems
        else:
            dispositions.append(disposition)
    # Un texte dont la structure échoue au contrôle ne donne aucun chunk (D-015).
    chunks = [] if report else [_chunk(d, inventory_row) for d in dispositions]
    return StructureResult(dispositions=dispositions, chunks=chunks, report=report)
