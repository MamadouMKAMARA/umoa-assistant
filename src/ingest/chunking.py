"""Découpage d'un texte en chunks de taille fixe avec leurs métadonnées.

Fonction pure : elle reçoit le texte concaténé, ses intervalles (`locate_parts`), la
position de début de chaque page (`concatenate`) et la ligne d'inventaire du texte
(D-012 point 4, D-014).
"""
from src.ingest.structure import Span


def _unique(items) -> list:
    """Les éléments sans doublon, dans l'ordre de première apparition."""
    return list(dict.fromkeys(items))


def text_metadata(inventory_row: dict) -> dict:
    """Métadonnées immuables du texte, lues dans sa ligne d'inventaire (D-016).

    Commun au découpage de taille fixe et au découpage par disposition. L'ordre des clés est
    fixe : il entre dans l'empreinte `chunks_sha` de l'index.
    """
    assujettis = [a.strip() for a in inventory_row["assujettis"].split(";") if a.strip()]
    return {
        "emetteur": inventory_row["emetteur"],
        "type_texte": inventory_row["type"],
        "numero": inventory_row["numero"],
        "date": inventory_row["date_adoption"],
        "assujettis": assujettis,
    }


def pages_covered(
    page_starts: list[tuple[int, int]], total: int, start: int, end: int
) -> list[int]:
    """Numéros des pages dont l'intervalle [début, début de la suivante[ recouvre [start, end[.

    Une page vide (début égal à celui de la suivante) n'a aucun caractère : jamais portée.
    Chaque page figure une fois dans `page_starts` : pas de doublon possible.
    """
    bounds = [p for p, _ in page_starts[1:]] + [total]
    return [
        number
        for (page_start, number), page_end in zip(page_starts, bounds)
        if page_start < page_end and page_start < end and start < page_end
    ]


def chunk_text(
    text: str,
    spans: list[Span],
    page_starts: list[tuple[int, int]],
    inventory_row: dict,
    size: int = 1000,
    overlap: int = 200,
) -> list[dict]:
    """Découpe `text` en chunks de `size` caractères qui se chevauchent de `overlap`.

    Les débuts avancent de `size - overlap` ; le dernier chunk peut être plus court.
    Un chunk porte un article, une partie ou une page dès qu'il en partage au moins un
    caractère (intervalles [début, fin[). `chemin` et `renvois` restent vides (D-014). Le statut
    et `remplace_par` ne sont pas dans le chunk : ils se lisent dans le registre (D-016).
    """
    if not 0 <= overlap < size:
        raise ValueError("il faut size > overlap >= 0")
    metadata = text_metadata(inventory_row)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        covered = [s for s in spans if s.start < end and start < s.end]
        chunks.append(
            {
                "chunk_id": f"{inventory_row['id']}-{len(chunks) + 1:04d}",
                "texte_id": inventory_row["id"],
                **metadata,
                "articles": _unique(s.article for s in covered if s.article is not None),
                "parties": _unique(s.part for s in covered),
                "pages": pages_covered(page_starts, len(text), start, end),
                "chemin": "",
                "renvois": [],
                "texte": text[start:end],
                "start": start,
                "end": end,
            }
        )
        if end == len(text):
            break
        start += size - overlap
    return chunks
