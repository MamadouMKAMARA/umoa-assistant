"""Tests de la fusion RRF (`src/retrieval/fusion.py`, ticket 07 de la phase 2)."""
import pytest

from src.retrieval.fusion import rrf


def ranked(*chunk_ids):
    return [{"chunk_id": c, "texte_id": "LBC-01", "articles": [1]} for c in chunk_ids]


def ids(fused):
    return [c["chunk_id"] for c in fused]


# Point 4. Somme de 1/(60 + rang) ; rien pour une liste où le chunk est absent
def test_rrf_sums_reciprocal_ranks_and_ignores_lists_without_the_chunk():
    fused = rrf({"dense": ranked("A", "B", "C"), "bm25": ranked("B", "D")})
    # A : 1/61 ; B : 1/62 + 1/61 ; C : 1/63 ; D : 1/62
    assert ids(fused) == ["B", "A", "D", "C"]
    assert [c["score"] for c in fused] == pytest.approx(
        [1 / 62 + 1 / 61, 1 / 61, 1 / 62, 1 / 63]
    )
    assert fused[0]["texte_id"] == "LBC-01"  # les champs du chunk sont conservés


def test_rrf_breaks_ties_by_best_rank_then_chunk_id_whatever_the_input_order():
    # Constante 0 (poids 1, 1/2, 1/4 : sommes exactes) : D = 1/1, X = 1/1, C = 1/2 + 1/2 = 1.
    dense, bm25 = ranked("D", "C"), ranked("X", "C")
    expected = ["D", "X", "C"]  # D et X : meilleur rang 1, par chunk_id ; C : meilleur rang 2
    assert ids(rrf({"dense": dense, "bm25": bm25}, k=0)) == expected
    assert ids(rrf({"bm25": bm25, "dense": dense}, k=0)) == expected


# Point 5. La constante est configurable
def test_changing_the_rrf_constant_changes_the_order():
    lists = {"dense": ranked("A", "Z", "B"), "bm25": ranked("Y", "W", "B")}
    # B : 2/(k + 3) ; A : 1/(k + 1). B passe devant dès que k > 1.
    assert ids(rrf(lists))[0] == "B"  # k = 60 par défaut : 2/63 > 1/61
    assert ids(rrf(lists, k=0))[0] == "A"  # 1 > 2/3
