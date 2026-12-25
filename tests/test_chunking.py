"""Tests du découpage en chunks (`src/ingest/chunking.py`, D-012 point 4, D-014).

La fonction est pure : les tests fabriquent de minuscules textes. Les tests sur les vrais
textes lisent `corpus/processed/<id>/pages.jsonl` (non versionné) et sont sautés si le
fichier est absent.
"""
import csv
import json
from pathlib import Path

import pytest

from src.ingest.chunking import chunk_text, text_metadata
from src.ingest.structure import Span, concatenate, locate_parts

ROOT = Path(__file__).resolve().parent.parent

ROW = {
    "id": "T",
    "type": "décision",
    "emetteur": "Émetteur X",
    "numero": "042",
    "date_adoption": "2023-12-21",
    "statut": "en vigueur",
    "remplace_par": "",
    "assujettis": "banques ; EPNFD ;  casinos ; ",
}


def _chunks(text, size=10, overlap=2, spans=None, page_starts=None, row=ROW):
    return chunk_text(
        text,
        spans if spans is not None else [],
        page_starts if page_starts is not None else [(0, 1)],
        row,
        size=size,
        overlap=overlap,
    )


def test_chunks_start_every_size_minus_overlap_and_only_the_last_one_is_shorter():
    text = "x" * 30
    chunks = _chunks(text)
    assert [c["start"] for c in chunks] == [0, 8, 16, 24]
    assert [c["end"] - c["start"] for c in chunks] == [10, 10, 10, 6]


def test_consecutive_chunks_share_exactly_overlap_characters():
    text = "".join(chr(97 + i % 26) for i in range(37))
    chunks = _chunks(text, size=10, overlap=3)
    for before, after in zip(chunks, chunks[1:]):
        assert before["end"] - after["start"] == 3
        assert before["texte"][-3:] == after["texte"][:3]


def test_default_size_gives_zero_one_and_two_chunks_for_0_1000_and_1001_characters():
    assert chunk_text("", [], [], ROW) == []
    one = chunk_text("a" * 1000, [], [(0, 1)], ROW)
    assert [(c["start"], c["end"]) for c in one] == [(0, 1000)]
    two = chunk_text("a" * 1001, [], [(0, 1)], ROW)
    assert [(c["start"], c["end"]) for c in two] == [(0, 1000), (800, 1001)]


def test_invalid_size_or_overlap_is_rejected():
    for size, overlap in [(10, 10), (10, 11), (10, -1), (0, 0)]:
        with pytest.raises(ValueError):
            _chunks("abc", size=size, overlap=overlap)


def test_chunks_rebuild_the_text_exactly_and_texte_is_the_slice_start_end():
    text = "".join(chr(97 + i % 26) for i in range(53))
    for size, overlap in [(10, 2), (10, 0), (7, 6)]:
        chunks = _chunks(text, size=size, overlap=overlap)
        assert all(c["texte"] == text[c["start"] : c["end"]] for c in chunks)
        rebuilt = chunks[0]["texte"] + "".join(c["texte"][overlap:] for c in chunks[1:])
        assert rebuilt == text


def test_chunk_ids_are_numbered_from_0001_in_order_and_stable_between_calls():
    row = {**ROW, "id": "T"}
    first = _chunks("x" * 30, row=row)
    again = _chunks("x" * 30, row=row)
    assert [c["chunk_id"] for c in first] == ["T-0001", "T-0002", "T-0003", "T-0004"]
    assert [c["chunk_id"] for c in again] == [c["chunk_id"] for c in first]


def test_two_texts_chunked_separately_have_their_own_prefix_and_restart_at_0001():
    a = _chunks("x" * 15, row={**ROW, "id": "A-1"})
    b = _chunks("y" * 15, row={**ROW, "id": "B-2"})
    assert [c["chunk_id"] for c in a] == ["A-1-0001", "A-1-0002"]
    assert [c["chunk_id"] for c in b] == ["B-2-0001", "B-2-0002"]
    assert {c["texte_id"] for c in a} == {"A-1"}


def _spans(*items):
    """items : (start, end, partie, article) ; la page est sans importance ici."""
    return [Span(a, b, part, art, 1) for a, b, part, art in items]


def _by_start(chunks):
    return {c["start"]: c for c in chunks}


def test_chunk_straddling_end_of_article_3_and_start_of_article_4_carries_both():
    spans = _spans((0, 10, "préambule", None), (10, 25, "dispositif", 3), (25, 40, "dispositif", 4))
    chunks = _by_start(_chunks("x" * 40, spans=spans))
    assert chunks[16]["articles"] == [3, 4]  # [16, 26[ partage le caractère 25 avec l'article 4
    assert chunks[16]["parties"] == ["dispositif"]  # deux articles, une seule partie


def test_chunk_ending_exactly_at_a_header_does_not_carry_that_article():
    spans = _spans((0, 10, "préambule", None), (10, 26, "dispositif", 3), (26, 40, "dispositif", 4))
    chunks = _by_start(_chunks("x" * 40, spans=spans))
    assert chunks[16]["end"] == 26
    assert chunks[16]["articles"] == [3]


def test_chunk_inside_preamble_or_annex_has_no_article_and_its_part_only():
    spans = _spans((0, 20, "préambule", None), (20, 50, "dispositif", 1), (50, 70, "annexe", None))
    chunks = _by_start(_chunks("x" * 70, size=10, overlap=0, spans=spans))
    assert (chunks[0]["articles"], chunks[0]["parties"]) == ([], ["préambule"])
    assert (chunks[60]["articles"], chunks[60]["parties"]) == ([], ["annexe"])


def test_chunk_straddling_two_parts_carries_both_in_text_order_without_duplicates():
    spans = _spans(
        (0, 12, "préambule", None), (12, 20, "dispositif", 1), (20, 30, "dispositif", 2),
        (30, 40, "annexe", None),
    )
    chunks = _by_start(_chunks("x" * 40, size=10, overlap=0, spans=spans))
    assert chunks[10]["parties"] == ["préambule", "dispositif"]
    assert chunks[10]["articles"] == [1]
    assert chunks[20]["parties"] == ["dispositif"]  # [20, 30[ : un seul article, une seule partie


def test_chunk_straddling_a_page_break_carries_both_pages_once_in_order():
    page_starts = [(0, 1), (12, 2), (24, 3)]
    chunks = _by_start(_chunks("x" * 30, size=10, overlap=0, page_starts=page_starts))
    assert chunks[0]["pages"] == [1]
    assert chunks[10]["pages"] == [1, 2]  # [10, 20[ chevauche la page 1 et la page 2
    assert chunks[20]["pages"] == [2, 3]  # la page 3 va jusqu'à la fin du texte


def test_chunk_has_exactly_the_mandatory_keys_with_inventory_metadata():
    chunk = _chunks("x" * 5)[0]
    assert set(chunk) == {
        "chunk_id", "texte_id", "emetteur", "type_texte", "numero", "date",
        "assujettis", "articles", "parties", "pages", "chemin", "renvois",
        "texte", "start", "end",
    }
    assert (chunk["emetteur"], chunk["type_texte"], chunk["numero"]) == ("Émetteur X", "décision", "042")
    assert chunk["date"] == "2023-12-21"
    assert chunk["assujettis"] == ["banques", "EPNFD", "casinos"]
    assert (chunk["chemin"], chunk["renvois"]) == ("", [])


def test_date_is_copied_verbatim_and_empty_fields_stay_empty_strings():
    row = {**ROW, "date_adoption": "2023-04 (version du texte modèle, à vérifier)", "numero": "",
           "assujettis": ""}
    chunk = _chunks("x" * 5, row=row)[0]
    assert chunk["date"] == "2023-04 (version du texte modèle, à vérifier)"
    assert chunk["numero"] == ""
    assert chunk["assujettis"] == []


def _inventory_row(texte_id: str) -> dict:
    with open(ROOT / "corpus" / "inventaire.csv", encoding="utf-8", newline="") as f:
        return next(r for r in csv.DictReader(f) if r["id"] == texte_id)


def test_chunks_of_an_abrogated_text_carry_neither_status_nor_replacement():
    # corpus/inventaire.csv, ligne LBC-05 : statut « abrogé », remplace_par « LBC-03 ».
    # Le statut se lit dans le registre à la requête (D-016), pas dans le chunk.
    chunk = _chunks("x" * 5, row=_inventory_row("LBC-05"))[0]
    assert "statut" not in chunk and "remplace_par" not in chunk
    assert chunk["texte_id"] == "LBC-05"


# --- Vrais textes (cache non versionné) -------------------------------------------------

TEXT_IDS = ["LBC-01", "LBC-02", "LBC-03", "LBC-04", "LBC-05", "LBC-06"]
CHUNK_COUNTS = {"LBC-01": 281, "LBC-02": 10, "LBC-03": 41, "LBC-04": 47, "LBC-05": 40, "LBC-06": 6}


def _real_chunks(texte_id: str):
    path = ROOT / "corpus" / "processed" / texte_id / "pages.jsonl"
    if not path.exists():
        pytest.skip(f"cache absent (non versionné) : {path}")
    pages = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    text, spans = locate_parts(pages)
    _, page_starts = concatenate(pages)
    return text, chunk_text(text, spans, page_starts, _inventory_row(texte_id))


@pytest.mark.parametrize("texte_id", TEXT_IDS)
def test_real_text_gives_the_expected_number_of_chunks(texte_id):
    _, chunks = _real_chunks(texte_id)
    assert len(chunks) == CHUNK_COUNTS[texte_id]


@pytest.mark.parametrize("texte_id", TEXT_IDS)
def test_real_text_is_rebuilt_exactly_from_its_chunks(texte_id):
    text, chunks = _real_chunks(texte_id)
    rebuilt = chunks[0]["texte"] + "".join(c["texte"][200:] for c in chunks[1:])
    assert rebuilt == text


@pytest.mark.parametrize("texte_id", TEXT_IDS)
def test_real_text_every_article_one_to_n_appears_in_at_least_one_chunk(texte_id):
    _, chunks = _real_chunks(texte_id)
    seen = {a for c in chunks for a in c["articles"]}
    expected = int(_inventory_row(texte_id)["nb_articles"])
    assert set(range(1, expected + 1)) <= seen


def test_chunk_starting_exactly_where_an_article_ends_does_not_carry_it():
    spans = _spans((0, 16, "dispositif", 1), (16, 40, "dispositif", 2))
    chunks = _by_start(_chunks("x" * 40, spans=spans))
    assert chunks[16]["articles"] == [2]


def test_chunks_on_exact_page_boundaries_carry_a_single_page():
    chunks = _chunks("x" * 30, size=10, overlap=0, page_starts=[(0, 1), (10, 2), (20, 3)])
    assert [c["pages"] for c in chunks] == [[1], [2], [3]]


def test_last_page_ends_at_the_end_of_the_text():
    chunks = _by_start(_chunks("x" * 31, size=10, overlap=0, page_starts=[(0, 1), (5, 2)]))
    assert chunks[20]["pages"] == [2]
    assert chunks[30]["pages"] == [2]


def test_text_metadata_reads_the_immutable_fields_of_an_inventory_row_in_a_fixed_order():
    metadata = text_metadata(ROW)
    assert list(metadata) == ["emetteur", "type_texte", "numero", "date", "assujettis"]
    assert metadata["assujettis"] == ["banques", "EPNFD", "casinos"]
    assert (metadata["type_texte"], metadata["date"]) == (ROW["type"], ROW["date_adoption"])


def test_pages_covered_is_public():
    from src.ingest.chunking import pages_covered

    assert pages_covered([(0, 1), (5, 2)], 10, 3, 7) == [1, 2]


def test_empty_page_is_never_carried_by_a_chunk():
    text, page_starts = concatenate(
        [{"page": n, "text": t} for n, t in [(1, "abc\n"), (2, ""), (3, "def\n")]]
    )
    chunks = chunk_text(text, [], page_starts, ROW)
    assert len(chunks) == 1
    assert chunks[0]["pages"] == [1, 3]
