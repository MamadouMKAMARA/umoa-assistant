"""Tests des métriques `recall_at_k` et `mrr` (`src/eval/metrics.py`, ticket 03).

Chaque cas est calculé à la main ; le calcul attendu est écrit en commentaire.
"""
import pytest

from src.eval.metrics import mrr, recall_at_k

# Q027 : un ministre étranger est une PPE (LU art. 2), obligations (LU art. 29),
# autorisation par l'organe exécutif (instruction 001-03-2025 art. 5).
Q027 = {("LBC-01", 2), ("LBC-01", 29), ("LBC-03", 5)}
NOISE = {("LBC-02", 8)}  # un chunk qui ne recouvre aucun couple attendu


# 1. Une question à un seul article, trouvé au rang 1
def test_single_article_found_at_rank_1():
    expected = {("LBC-02", 6)}
    ranked = [{("LBC-02", 6)}, NOISE, NOISE, NOISE, NOISE]
    assert recall_at_k(expected, ranked, k=5) == 1.0  # 1 couple retrouvé sur 1
    assert mrr(expected, ranked, k=5) == 1.0  # 1/1


# 2. Q027 : recall partiel sur une question multi-textes
def test_q027_partial_recall_across_two_texts():
    ranked = [NOISE, {("LBC-01", 2)}, NOISE, {("LBC-03", 5)}, NOISE]
    assert recall_at_k(Q027, ranked, k=5) == pytest.approx(2 / 3)  # art. 29 manque
    assert mrr(Q027, ranked, k=5) == pytest.approx(1 / 2)  # premier bon chunk au rang 2


# 3. Le même article recouvert par deux chunks ne compte qu'une fois
def test_same_article_found_twice_counts_once():
    expected = {("LBC-01", 29), ("LBC-03", 5)}
    ranked = [{("LBC-01", 29)}, NOISE, {("LBC-01", 29)}, NOISE, NOISE]
    assert recall_at_k(expected, ranked, k=5) == pytest.approx(1 / 2)  # pas 2/2


# 4. Aucun couple attendu dans le top-k
def test_nothing_found_gives_zero():
    ranked = [NOISE] * 5
    assert recall_at_k(Q027, ranked, k=5) == 0.0
    assert mrr(Q027, ranked, k=5) == 0.0


# 5. Premier bon chunk au rang 3
def test_first_relevant_chunk_at_rank_3():
    ranked = [NOISE, NOISE, {("LBC-01", 29)}, {("LBC-01", 2)}, NOISE]
    assert mrr(Q027, ranked, k=5) == pytest.approx(1 / 3)  # le rang 4 ne change rien


# 6. Un bon chunk au-delà de k ne compte pas
def test_relevant_chunk_beyond_k_is_ignored():
    expected = {("LBC-02", 6)}
    ranked = [NOISE] * 5 + [{("LBC-02", 6)}] + [NOISE] * 4  # bon chunk au rang 6
    assert recall_at_k(expected, ranked, k=5) == 0.0
    assert mrr(expected, ranked, k=5) == 0.0
    assert recall_at_k(expected, ranked, k=10) == 1.0
    assert mrr(expected, ranked, k=10) == pytest.approx(1 / 6)


# 7. Le couple doit correspondre en entier : bon texte ET bon article
def test_pair_must_match_both_text_and_article():
    expected = {("LBC-01", 29)}
    ranked = [{("LBC-02", 29)}, {("LBC-01", 28)}]  # bon numéro / mauvais texte, et l'inverse
    assert recall_at_k(expected, ranked, k=5) == 0.0
    assert mrr(expected, ranked, k=5) == 0.0


# 8. Un chunk de préambule ou d'annexe (ensemble vide) ne compte jamais
def test_preamble_or_annex_chunk_never_counts():
    expected = {("LBC-02", 6)}
    ranked = [set(), set(), {("LBC-02", 6)}]
    assert recall_at_k(expected, ranked, k=2) == 0.0
    assert mrr(expected, ranked, k=3) == pytest.approx(1 / 3)  # les chunks vides gardent leur rang


# 9. Moins de chunks que k
def test_fewer_chunks_than_k():
    ranked = [NOISE, {("LBC-01", 29)}, NOISE]  # 3 chunks seulement
    assert recall_at_k(Q027, ranked, k=10) == pytest.approx(1 / 3)
    assert mrr(Q027, ranked, k=10) == pytest.approx(1 / 2)


# Constats d'audit : un chunk qui recouvre deux couples attendus, et Q027 retrouvée en entier
def test_one_chunk_covering_two_expected_pairs():
    ranked = [{("LBC-01", 2), ("LBC-01", 29)}, NOISE]  # chunk à cheval sur les art. 2 et 29
    assert recall_at_k(Q027, ranked, k=5) == pytest.approx(2 / 3)
    assert mrr(Q027, ranked, k=5) == 1.0


def test_q027_fully_recovered():
    ranked = [NOISE, {("LBC-01", 2), ("LBC-01", 29)}, {("LBC-03", 5)}]
    assert recall_at_k(Q027, ranked, k=5) == 1.0  # 3 couples sur 3
    assert mrr(Q027, ranked, k=5) == pytest.approx(1 / 2)


# Constat d'audit 2 : les chunks peuvent arriver en listes (comme `articles` dans chunk_text)
def test_chunks_given_as_lists_are_accepted_by_both_metrics():
    ranked = [[("LBC-02", 8)], [("LBC-01", 29), ("LBC-01", 2)]]
    assert recall_at_k(Q027, ranked, k=5) == pytest.approx(2 / 3)
    assert mrr(Q027, ranked, k=5) == pytest.approx(1 / 2)


# 10. Entrées invalides : refus non exclu, ou k absurde
@pytest.mark.parametrize("metric", [recall_at_k, mrr])
def test_empty_expected_raises(metric):
    with pytest.raises(ValueError):
        metric(set(), [NOISE], k=5)


@pytest.mark.parametrize("metric", [recall_at_k, mrr])
@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_raises(metric, k):
    with pytest.raises(ValueError):
        metric(Q027, [NOISE], k=k)
