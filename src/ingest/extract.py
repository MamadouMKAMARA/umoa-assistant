"""Extraction du texte des PDF, page par page (D-012).

Texte natif via PyMuPDF ; si une page rend moins de `min_chars` caractères
(scan sans couche de texte), elle passe à l'OCR Tesseract en français.
Le résultat est mis en cache dans `<cache_dir>/<texte_id>/pages.jsonl`.
"""
import csv
import json
from pathlib import Path

import pymupdf

def ocr_page(page) -> str:
    """OCR français d'une page PyMuPDF, rendue à 300 dpi (`full=True` : page entière).

    PyMuPDF trouve lui-même le dossier `tessdata` (variable `TESSDATA_PREFIX`, sinon
    via `tesseract`) et lève `RuntimeError` s'il ne le trouve pas.
    """
    textpage = page.get_textpage_ocr(language="fra", dpi=300, full=True)
    return page.get_text(textpage=textpage)


def _read_cache(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_cache(path: Path, pages: list[dict]) -> None:
    """Écriture atomique : fichier temporaire puis rename, jamais de cache partiel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(page, ensure_ascii=False) + "\n")
    tmp.replace(path)


def extract_pages(
    pdf_path: Path, texte_id: str, cache_dir: Path | None = None, min_chars: int = 50
) -> list[dict]:
    """Retourne une entrée `{texte_id, page, text, ocr}` par page (page 1-based)."""
    cache_file = Path(cache_dir) / texte_id / "pages.jsonl" if cache_dir is not None else None
    if cache_file is not None and cache_file.exists():
        return _read_cache(cache_file)

    pages = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text()
            use_ocr = len(text.strip()) < min_chars
            if use_ocr:
                text = ocr_page(page)
            pages.append({"texte_id": texte_id, "page": number, "text": text, "ocr": use_ocr})

    if cache_file is not None:
        _write_cache(cache_file, pages)
    return pages


def main() -> None:
    """Extrait les textes de `corpus/inventaire.csv` vers `corpus/processed/`."""
    root = Path(__file__).resolve().parents[2]
    with (root / "corpus" / "inventaire.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        pdf = root / "corpus" / "raw" / "reglementation" / row["fichier"]
        pages = extract_pages(pdf, row["id"], cache_dir=root / "corpus" / "processed")
        n_ocr = sum(p["ocr"] for p in pages)
        print(f"{row['id']}: {len(pages)} pages, {n_ocr} en OCR")


if __name__ == "__main__":
    main()
