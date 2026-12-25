"""Métriques de recherche de la phase 1 : recall@k et MRR (D-012 point 7, D-014 points 3 et 10).

Les deux fonctions sont pures : elles ne savent rien des chunks ni de l'index. Elles reçoivent :

- `expected` : les couples (texte, article) attendus pour une question, par exemple
  `{("LBC-01", 2), ("LBC-01", 29), ("LBC-03", 5)}` pour Q027 ;
- `ranked` : pour chaque chunk renvoyé par la recherche, dans l'ordre du classement,
  l'ensemble des couples (texte, article) qu'il recouvre. `ranked[0]` est le chunk de rang 1.
  Un chunk de préambule ou d'annexe recouvre l'ensemble vide ;
- `k` : le nombre de premiers chunks pris en compte.

Un couple n'est « retrouvé » que s'il correspond en entier : bon texte ET bon article.

Les questions de refus (sans couple attendu) sont exclues avant l'appel : un `expected` vide
est donc un bug et lève `ValueError`, comme un `k` négatif ou nul.

Le corps des deux fonctions est écrit par l'utilisateur (récit 31 de la spec, skill `teach`).
"""

Pair = tuple[str, int]  # (texte_id, numéro d'article), par exemple ("LBC-01", 29)


def recall_at_k(expected: set[Pair], ranked: list[set[Pair]], k: int) -> float:
    """Part des couples attendus recouverts par au moins un des k premiers chunks.

    Un couple recouvert par plusieurs chunks ne compte qu'une fois. S'il y a moins de k
    chunks, on prend tous ceux qui sont là.

    Exemple (Q027, 3 couples attendus) : si les 5 premiers chunks recouvrent
    ("LBC-01", 2) et ("LBC-03", 5), recall_at_k(..., k=5) vaut 2/3.

    Lève ValueError si `expected` est vide ou si k <= 0.
    """
    expected = set(expected)
    if not expected:
        raise ValueError("expected ne peut pas être vide")
    if k <= 0:
        raise ValueError("k doit être strictement positif")
    ranked = ranked[:k]  # ne garder que les k premiers chunks
    result = set()
    for chunk in ranked:
        result.update(chunk)
    return len(expected & result) / len(expected)


def mrr(expected: set[Pair], ranked: list[set[Pair]], k: int) -> float:
    """Inverse du rang (compté à partir de 1) du premier des k premiers chunks qui recouvre
    au moins un couple attendu ; 0.0 si aucun ne le fait.

    C'est le *reciprocal rank* d'une seule question ; la moyenne sur les questions (le « M »
    de MRR) est faite à l'agrégation (ticket 04).

    Exemple : premier bon chunk au rang 3 → 1/3.

    Lève ValueError si `expected` est vide ou si k <= 0.
    """
    expected = set(expected)
    if not expected:
        raise ValueError("expected ne peut pas être vide")
    if k <= 0:
        raise ValueError("k doit être strictement positif")
    ranked = ranked[:k]
    for i, chunk in enumerate(ranked, start=1):
        if expected & set(chunk):  # accepte aussi une liste (les `articles` des chunks en sont)
            return 1 / i
    return 0.0
