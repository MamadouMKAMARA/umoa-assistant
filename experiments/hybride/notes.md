# Run `hybride` (ticket 07 de la phase 2), 2026-11-10

Run `nettoyage` (un chunk par disposition, pages nettoyées, `bge-m3` dense) plus une recherche lexicale BM25 écrite à la main (`src/retrieval/bm25.py`). La tokenisation passe en minuscules, retire les accents, développe les ligatures (œ → oe), retire les mots vides français et ne fait aucune racinisation ; k1 = 1,5 et b = 0,75. Les deux listes sont fusionnées par RRF (k = 60) : chaque recherche rend 50 candidats, la fusion en garde 10. BM25 se construit en mémoire sur les 440 chunks de `indexes/bge-m3-dispositions-nettoyage/`. Le run est comparé à `nettoyage` ; les avertissements « pipeline, bm25 diffèrent » sont attendus.

## Prédit contre obtenu

| Groupe | n | recall@10 06 → obtenu | recall@5 | MRR | Prédiction |
| --- | --- | --- | --- | --- | --- |
| **Global** | 28 | 0,807 → **0,839** | 0,768 → 0,750 | 0,684 → **0,677** | ≈ 0,85 ; MRR ≈ 0,69 |
| simple | 9 | 1,000 → 1,000 | 1,000 → 1,000 | 0,833 → 0,870 | même ordre |
| synonyme | 6 | 0,583 → 0,583 | 0,583 → 0,500 | 0,500 → 0,431 | même ordre |
| multi-textes | 5 | 0,717 → **0,700** | 0,600 → 0,600 | 0,700 → 0,700 | même ordre |
| version | 5 | 0,900 → 0,900 | 0,800 → 0,800 | 0,629 → 0,589 | même ordre |
| piège | 2 | 1,000 → 1,000 | | 1,000 → 1,000 | (moins de 3 questions : pas de conclusion) |
| renvoi | 1 | 0,000 → 1,000 | | 0,000 → 0,100 | (moins de 3 questions : pas de conclusion) |
| facile | 7 | 0,857 → 1,000 | 0,857 → 0,857 | 0,643 → 0,633 | |
| moyenne | 13 | 0,808 → 0,769 | 0,769 → 0,731 | 0,665 → 0,675 | |
| difficile | 8 | 0,760 → 0,812 | 0,688 → 0,688 | 0,750 → 0,719 | |

La prédiction se vérifie pour les références, mais pas pour le reste. Le recall@10 monte (+0,032, un peu sous les 0,85 prédits). Le MRR, lui, baisse légèrement au lieu de monter (0,684 → 0,677, pour 0,69 prédit). Le recall@5 baisse aussi. Le « même ordre par type » ne tient pas : synonyme et version perdent du MRR, et multi-textes perd du recall@10.

## Par étape : BM25 seul fait mieux que la fusion

| Étape (top 10) | recall@5 | recall@10 | MRR |
| --- | --- | --- | --- |
| dense | 0,768 | 0,807 | 0,684 |
| bm25 | 0,735 | **0,869** | 0,606 |
| fused (RRF) | 0,750 | 0,839 | 0,677 |

Réservoirs de candidats (recall des articles attendus, calculé depuis `traces.jsonl`) :

| Réservoir | recall |
| --- | --- |
| dense top 10 / top 20 / top 50 | 0,807 / 0,842 / **0,976** |
| bm25 top 10 / top 50 | 0,869 / 0,938 |
| union des deux top 10 | **0,914** |
| union des deux top 50 | 0,976 |

- **BM25 seul a le meilleur recall@10** (0,869), mais il classe moins bien : son MRR (0,606) est le plus bas des trois étapes.
- **La fusion perd une partie de ce que les deux recherches trouvent** : l'union des deux top 10 contient 0,914 des articles attendus, et la fusion n'en garde que 0,839. RRF tasse les deux listes l'une sur l'autre. Un article trouvé haut par une seule recherche se fait doubler par des chunks moyens dans les deux.
- **Pour le reranker (ticket 08), BM25 n'agrandit pas le réservoir** : le top 50 de la recherche dense contient déjà 0,976 des articles attendus, autant que l'union des deux top 50.

## Ce qui change, question par question

- **Gagnées grâce à BM25** :
  - Q005, la référence exacte « décision n° 021, article 72 », ratée depuis la phase 1 : `LBC-02:art-8` passe de rien à rang 10, juste dans le top 10. BM25 seul la classait plus haut.
  - Q004 (synonyme) : 0,5 → 1,0.
  - Q008 (multi-textes) : 0,5 → 1,0.
- **Perdues dans la fusion** (`first_losing_stage` = `fused` : une recherche avait l'article dans son top 10, la fusion l'a sorti) :
  - Q012 (synonyme) : 0,5 → 0.
  - Q026 (multi-textes) : 0,75 → 0,5.
  - Q027 (multi-textes) : 0,33 → 0.
- **Rangs** : 4 questions montent (Q006, Q008, Q009, Q019) et 5 descendent (Q001, Q004, Q011, Q021, Q024), d'une à deux places.

## Places du top 10 prises par des dispositions hors dispositif

26 sur 280, contre 28 au run 06. Indulgences : 1 « touche mince », inchangée.

## Critère de D-005

- **Recall@10 global** : en hausse (+0,032).
- **MRR** : en légère baisse (−0,007).
- **Type multi-textes** (5 questions) : son recall@10 baisse de 0,717 à 0,700, une perte d'un quart d'article (Q026, Q027) que Q008 ne compense pas. D-005 annule tout changement qui fait baisser le recall@10 d'un type d'au moins 3 questions.

**Configuration refusée selon D-005.** La référence reste `nettoyage`.

## Leçon

- BM25 apporte ce qu'on attendait : les numéros exacts (Q005). Mais RRF à poids égaux le noie dans la recherche dense, au lieu d'additionner les deux.
- Les pistes, à mesurer chacune par sa propre prédiction : une fusion pondérée, ou le reranker du ticket 08 appliqué au top 50 dense, dont le recall plafonne à 0,976.
- Ajuster les poids ou le k de la fusion sur ces 28 questions reviendrait à régler le système sur le jeu de test (surapprentissage).
