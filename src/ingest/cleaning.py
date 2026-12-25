"""Nettoyage des pages avant le découpage (ticket 06, D-005 étape 2, D-014 point 4).

Le nettoyage s'applique aux pages, avant `structure_text` : les chunks et les intervalles
d'articles du score sont ainsi calculés sur le même texte.
"""
import hashlib
import re
from pathlib import Path

CLEANING_RULES = ["page_numbers", "letterhead"]


def rules_sha() -> str:
    """Empreinte de ce module : un index nettoyé l'enregistre, le run la compare.

    Si les règles changent après le build, les intervalles du score (recalculés au run)
    ne s'aligneraient plus sur les chunks de l'index, sans erreur visible.
    """
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

# Une ligne faite seulement d'un nombre de 1 à 3 chiffres, tirets ou espaces autour admis.
_PAGE_NUMBER_RE = re.compile(r"\s*[-–—]?\s*\d{1,3}\s*[-–—]?\s*")


def _drop_page_numbers(lines: list[str]) -> list[str]:
    return [line for line in lines if not _PAGE_NUMBER_RE.fullmatch(line.rstrip("\r\n"))]


# Papier à en-tête de la BCEAO (page 1 seulement) : de « Avenue Abdoulaye FADIGA » à la
# première ligne contenant « www. » parmi les 6 suivantes ; le bruit OCR du reste est toléré.
_LETTERHEAD_START = "Avenue Abdoulaye FADIGA"
_LETTERHEAD_END = "www."
_LETTERHEAD_WINDOW = 6


def _drop_letterhead(lines: list[str]) -> list[str]:
    """Retire le bloc d'en-tête ; sans ligne « www. » dans la fenêtre, ne retire rien."""
    for i, line in enumerate(lines):
        if _LETTERHEAD_START not in line:
            continue
        for j in range(i + 1, min(i + 1 + _LETTERHEAD_WINDOW, len(lines))):
            if _LETTERHEAD_END in lines[j]:
                return lines[:i] + lines[j + 1 :]
        return lines
    return lines


def clean_pages(pages: list[dict], rules: list[str]) -> list[dict]:
    """Nouvelles pages (même `page`, même ordre) dont le texte perd les lignes retirées."""
    unknown = [r for r in rules if r not in CLEANING_RULES]
    if unknown:
        raise ValueError(f"règle de nettoyage inconnue : {unknown} (parmi {CLEANING_RULES})")
    result = []
    for page in pages:
        lines = page["text"].splitlines(keepends=True)
        if "letterhead" in rules and page["page"] == 1:
            lines = _drop_letterhead(lines)
        if "page_numbers" in rules:
            lines = _drop_page_numbers(lines)
        result.append({**page, "text": "".join(lines)})
    return result
