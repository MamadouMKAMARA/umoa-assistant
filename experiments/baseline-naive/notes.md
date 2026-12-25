# Run `baseline-naive` (2026-11-07)

Baseline naïve de la phase 1 (D-012, D-014) : extraction PyMuPDF + OCR Tesseract, chunks fixes de 1 000 caractères avec 200 de recouvrement, recherche dense `bge-m3` exhaustive (cosinus), k = 10, ni reranker ni génération. Code commité (`35fb542`, `git_dirty: false`).

28 questions notées sur 30 (les 2 questions « refus » n'ont pas d'article attendu).

## Prédit contre obtenu (recall@10, sauf mention)

| Groupe | n | Prédit | Obtenu | Écart |
| --- | --- | --- | --- | --- |
| **Global recall@10** | 28 | 0,60 – 0,66 | **0,786** | + 0,13 à + 0,19 |
| Global recall@5 | 28 | — | 0,696 | |
| **Global MRR** | 28 | ≈ 0,60 | **0,603** | ≈ 0 |
| simple | 9 | ≈ 0,73 | 1,00 | + 0,27 |
| synonyme | 6 | non prédit | 0,583 | (le plus faible) |
| multi-textes | 5 | < 0,58 | 0,60 | ≈ 0 |
| version | 5 | non prédit | 0,90 | |
| facile | 7 | ≈ 0,73 | 0,857 | + 0,13 |
| moyenne | 13 | ≈ 0,62 | 0,808 | + 0,19 |
| difficile | 8 | < 0,58 | 0,688 | + 0,11 |

Groupes de moins de 3 questions, sans conclusion : piège (n = 2, recall@10 = 1,00), renvoi (n = 1, 0,00).

## Ce qui marche

- **Questions simples** : 9 sur 9 retrouvées dans le top-10, 6 au premier rang. Quand la question reprend les mots de l'article, la recherche dense suffit.
- **Versions** : 0,90 ; les deux textes sont retrouvés pour Q022, mais seulement un des deux pour Q021.
- **L'ordre des difficultés est respecté** (facile > moyenne > difficile), mais tous les niveaux sont plus hauts que prévu.

## Ce qui échoue

- **Le classement plus que le rappel.** MRR à 0,60 et recall@5 à 0,70 contre 0,79 en recall@10 : le bon article est souvent trouvé, mais pas en tête (rangs 4 à 9 pour Q004, Q006, Q008, Q011, Q021, Q024). Un reranker vise exactement ce point.
- **Synonymes (0,58)** : c'est le type le plus faible, pas les multi-textes comme prévu. Q027 (« ministre d'un pays étranger ») et Q028 (« cryptomonnaies ») ne trouvent aucun article attendu : le vocabulaire de la question ne recoupe probablement pas celui des articles (à vérifier dans les textes, règle 1). Q009 et Q012 ne trouvent qu'un des deux articles attendus.
- **Références explicites** : Q005 (« décision n° 021 », « article 72 ») ne trouve pas `LBC-02:8` ; le top-10 est rempli de préambules et d'articles 1. Un numéro de texte ou d'article est un signal lexical, que l'embedding dense ne capte pas bien. Un seul cas (n = 1) : piste, pas conclusion.
- **Multi-textes (0,60)** : il manque souvent le deuxième texte (Q008, Q026), et Q027 n'en trouve aucun.

## Indulgences de la baseline (D-014)

- **Articles « trouvés » avec moins de 100 caractères partagés** : 0. Aucun succès ne repose sur un chunk qui effleure seulement l'article attendu.
- **Places du top-10 prises par le préambule ou les annexes** (chunks sans dispositif) : 21 sur 280 (7,5 %). Elles se concentrent sur les questions en échec : 3 pour Q005 (préambules), 3 pour Q027 (annexes), 2 pour Q028 (préambules).

## Reproductibilité

Relancé avec `--rerun-of baseline-naive` dans un dossier temporaire : `metrics.json` et `per_question.csv` identiques octet pour octet.

## Prochaine expérience (proposition, règle 2)

1. **Recherche hybride dense + BM25** (fusion de classements) : vise Q005 (numéros) et une partie des synonymes, quand la question emploie un terme exact du texte.
2. **Reranker cross-encoder** sur le top-k : vise l'écart entre recall@10 (0,79) et MRR (0,60).
3. **Expansion de requête à partir de `docs/glossaire.md`** : vise les synonymes (Q027, Q028).

Chaque piste demandera sa propre prédiction (règle 8).
