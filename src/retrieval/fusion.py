"""Fusion de classements par rang : Reciprocal Rank Fusion (ticket 07, D-005 étape 3)."""

RRF_K = 60


def rrf(ranked_lists: dict[str, list[dict]], k: int = RRF_K) -> list[dict]:
    """Fusionne des listes classées (nom -> chunks du meilleur au moins bon).

    Le score d'un chunk est la somme de 1 / (k + rang) sur les listes qui le contiennent
    (rang à partir de 1) ; rien n'est ajouté pour une liste où il est absent. Les égalités
    sont départagées par le meilleur rang obtenu, puis par `chunk_id` : l'ordre est
    déterministe, quel que soit l'ordre des listes. Rend les chunks (champs de la première
    liste qui le contient, par ordre alphabétique des noms) avec `score` = score fusionné, du meilleur au moins bon.
    """
    chunks: dict[str, dict] = {}
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for name in sorted(ranked_lists):  # ordre fixe : le score ne dépend pas de l'ordre des clés
        for rank, chunk in enumerate(ranked_lists[name], start=1):
            chunk_id = chunk["chunk_id"]
            chunks.setdefault(chunk_id, chunk)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
            best_rank[chunk_id] = min(best_rank.get(chunk_id, rank), rank)
    order = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid], cid))
    return [{**chunks[cid], "score": scores[cid]} for cid in order]
