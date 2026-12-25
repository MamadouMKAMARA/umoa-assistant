"""Tests de l'extraction page par page (`src/ingest/extract.py`, D-012).

Les PDF du corpus ne sont pas versionnés : les tests qui les lisent sont sautés s'ils
sont absents. Les tests du cache et du seuil `min_chars` utilisent un PDF synthétique
minuscule créé dans `tmp_path` et un OCR remplacé par une fonction connue.
"""
import json
import re
from pathlib import Path

import pymupdf
import pytest

RAW = Path(__file__).resolve().parent.parent / "corpus" / "raw" / "reglementation"
LBC01 = RAW / "LBC-01_loi-uniforme.pdf"
LBC06 = RAW / "LBC-06_decision-003-2024.pdf"

LONG_TEXT = "Texte neutre de remplissage pour un test. " * 5  # > 50 caractères
OCR_STUB = "TEXTE RENDU PAR L'OCR DE TEST"


def _require(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"PDF absent (non versionné) : {path.name}")


def _make_pdf(path: Path) -> Path:
    """Page 1 : texte long ; page 2 : vide."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 500, 300), LONG_TEXT, fontsize=11)
    doc.new_page()
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def synthetic_pdf(tmp_path):
    return _make_pdf(tmp_path / "synthetique.pdf")


@pytest.fixture
def ocr_calls(monkeypatch):
    """Remplace l'OCR par un stub et enregistre ses appels."""
    from src.ingest import extract

    calls = []

    def fake_ocr(page):
        calls.append(page)
        return OCR_STUB

    monkeypatch.setattr(extract, "ocr_page", fake_ocr)
    return calls


def test_native_pdf_has_one_page_per_pdf_page_without_ocr():
    _require(LBC01)
    from src.ingest.extract import extract_pages

    pages = extract_pages(LBC01, "LBC-01")

    assert len(pages) == 85
    assert [p["page"] for p in pages] == list(range(1, 86))
    assert not any(p["ocr"] for p in pages)
    assert {p["texte_id"] for p in pages} == {"LBC-01"}
    assert all(isinstance(p["text"], str) and p["text"].strip() for p in pages)


def test_scanned_pdf_is_ocrised_and_contains_known_phrase():
    _require(LBC06)
    from src.ingest.extract import extract_pages

    pages = extract_pages(LBC06, "LBC-06")

    assert len(pages) == 2
    assert all(p["ocr"] for p in pages)
    text = re.sub(r"\s+", " ", " ".join(p["text"] for p in pages)).lower()
    assert "conseil des ministres" in text


def test_page_below_min_chars_goes_to_ocr_and_other_page_does_not(synthetic_pdf, ocr_calls):
    from src.ingest.extract import extract_pages

    pages = extract_pages(synthetic_pdf, "SYN-01")

    assert [p["page"] for p in pages] == [1, 2]
    assert [p["ocr"] for p in pages] == [False, True]
    assert pages[1]["text"] == OCR_STUB
    assert "Texte neutre" in pages[0]["text"]
    assert len(ocr_calls) == 1


def test_min_chars_threshold_is_configurable(synthetic_pdf, ocr_calls):
    from src.ingest.extract import extract_pages

    pages = extract_pages(synthetic_pdf, "SYN-01", min_chars=10_000)

    assert [p["ocr"] for p in pages] == [True, True]
    assert len(ocr_calls) == 2


def test_cache_writes_one_json_line_per_page(synthetic_pdf, ocr_calls, tmp_path):
    from src.ingest.extract import extract_pages

    cache = tmp_path / "cache"
    pages = extract_pages(synthetic_pdf, "SYN-01", cache_dir=cache)

    jsonl = cache / "SYN-01" / "pages.jsonl"
    assert jsonl.exists()
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert records == pages
    for rec in records:
        assert set(rec) == {"texte_id", "page", "text", "ocr"}


def test_cache_keeps_accents_unescaped(tmp_path, monkeypatch):
    from src.ingest import extract

    doc = pymupdf.open()
    doc.new_page()
    path = tmp_path / "vide.pdf"
    doc.save(path)
    doc.close()
    monkeypatch.setattr(extract, "ocr_page", lambda page: "États membres de l'Union")

    extract.extract_pages(path, "SYN-02", cache_dir=tmp_path / "cache")

    raw = (tmp_path / "cache" / "SYN-02" / "pages.jsonl").read_text(encoding="utf-8")
    assert "États membres" in raw
    assert "\\u" not in raw


def test_cache_is_reused_without_opening_pdf_or_running_ocr(
    synthetic_pdf, ocr_calls, tmp_path, monkeypatch
):
    from src.ingest import extract

    cache = tmp_path / "cache"
    first = extract.extract_pages(synthetic_pdf, "SYN-01", cache_dir=cache)
    calls_after_first = len(ocr_calls)

    def boom(page):
        raise AssertionError("OCR relancé alors que le cache existe")

    monkeypatch.setattr(extract, "ocr_page", boom)
    missing_pdf = tmp_path / "n_existe_pas.pdf"

    second = extract.extract_pages(missing_pdf, "SYN-01", cache_dir=cache)

    assert second == first
    assert calls_after_first == 1


# --- Boucle de correction A1 : constats d'audit ---------------------------------------


def test_ocr_of_scanned_pdf_uses_french_model_not_english():
    """Mots accentués en è : `fra` les restitue, `eng` les lit « aprés », « chéque »...

    Mesuré sur LBC-06 (OCR à 300 dpi, tesseract eng vs fra) : « monétaire » ne distingue
    PAS les deux modèles (présent dans les deux sorties) ; « après », « chèque » et
    « clientèle » (pages.jsonl de LBC-06) n'apparaissent qu'avec `fra`.
    """
    _require(LBC06)
    from src.ingest.extract import extract_pages

    pages = extract_pages(LBC06, "LBC-06")

    text = re.sub(r"\s+", " ", " ".join(p["text"] for p in pages)).lower()
    for word in ("après", "chèque", "clientèle"):
        assert word in text


def _make_text_pdf(path: Path, texts: list[str]) -> Path:
    """Un PDF dont chaque page porte `texts[i]` sur une seule ligne (texte natif)."""
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_text((50, 100), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


@pytest.mark.parametrize(
    "native_text, expected_ocr",
    [
        ("a" * 49, True),
        ("a" * 50, False),
        ("a" * 10 + " " * 200, True),  # beaucoup d'espaces, 10 caractères utiles
        ("   ", True),
    ],
    ids=["49_chars", "50_chars", "padded_with_spaces", "only_spaces"],
)
def test_min_chars_boundary_counts_stripped_characters(
    tmp_path, ocr_calls, native_text, expected_ocr
):
    from src.ingest.extract import extract_pages

    pdf = _make_text_pdf(tmp_path / "seuil.pdf", [native_text])
    # La fixture doit bien produire le nombre de caractères voulu côté PyMuPDF.
    with pymupdf.open(pdf) as doc:
        native_len = len(doc[0].get_text().strip())
    assert native_len == len(native_text.strip())

    pages = extract_pages(pdf, "SYN-03")

    assert pages[0]["ocr"] is expected_ocr
    assert len(ocr_calls) == (1 if expected_ocr else 0)


def test_cache_dir_none_writes_no_file(synthetic_pdf, ocr_calls, tmp_path, monkeypatch):
    from src.ingest.extract import extract_pages

    workdir = tmp_path / "cwd_vide"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    pages = extract_pages(synthetic_pdf, "SYN-01", cache_dir=None)

    assert len(pages) == 2
    assert list(workdir.rglob("*")) == []


def test_cache_write_failure_leaves_no_pages_jsonl(synthetic_pdf, ocr_calls, tmp_path, monkeypatch):
    from src.ingest import extract

    real_dumps = json.dumps
    count = {"n": 0}

    def failing_dumps(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 2:
            raise RuntimeError("erreur simulée pendant l'écriture du cache")
        return real_dumps(*args, **kwargs)

    monkeypatch.setattr(extract.json, "dumps", failing_dumps)
    cache = tmp_path / "cache"

    with pytest.raises(RuntimeError):
        extract.extract_pages(synthetic_pdf, "SYN-01", cache_dir=cache)

    assert count["n"] == 2
    assert not (cache / "SYN-01" / "pages.jsonl").exists()
