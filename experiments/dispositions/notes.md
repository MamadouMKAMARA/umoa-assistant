# Run `dispositions` (ticket 05 de la phase 2), 2026-11-10

Un chunk par disposition (article, définition `art-N:def-M`, annexe, préambule ; D-015), `bge-m3` dense, k = 10, sans nettoyage, BM25 ni reranker. Index `indexes/bge-m3-dispositions/` : 440 chunks, aucun texte écarté par le contrôle de structure. Comparé à `baseline-naive` (chunks de 1 000 caractères, chevauchement 200). Les avertissements « inventory_sha, chunking, pipeline diffèrent » sont attendus : inventaire enrichi au ticket 01, pipeline en candidats v2 au ticket 02, découpage changé ici.

## Prédit contre obtenu

| Groupe | n | recall@10 baseline → obtenu | recall@5 | MRR | Prédiction |
| --- | --- | --- | --- | --- | --- |
| **Global** | 28 | 0,786 → **0,807** | 0,696 → 0,768 | 0,603 → **0,678** | ≈ 0,80 ; MRR ≈ 0,65 |
| simple | 9 | 1,000 → 1,000 | 0,889 → 1,000 | 0,750 → 0,833 | même ordre |
| synonyme | 6 | 0,583 → 0,583 | 0,583 → 0,583 | 0,464 → 0,492 | même ordre |
| multi-textes | 5 | 0,600 → 0,717 | 0,500 → 0,600 | 0,622 → 0,683 | peut-être en baisse |
| version | 5 | 0,900 → 0,900 | 0,700 → 0,800 | 0,583 → 0,622 | même ordre |
| piège | 2 | 1,000 → 1,000 | | 0,667 → 1,000 | (moins de 3 questions : pas de conclusion) |
| renvoi | 1 | 0,000 → 0,000 | | 0,000 → 0,000 | (moins de 3 questions : pas de conclusion) |
| facile | 7 | 0,857 → 0,857 | 0,714 → 0,857 | 0,631 → 0,643 | même ordre |
| moyenne | 13 | 0,808 → 0,808 | 0,731 → 0,769 | 0,599 → 0,659 | même ordre |
| difficile | 8 | 0,688 → 0,760 | 0,625 → 0,688 | 0,587 → 0,740 | même ordre |

La prédiction globale est juste (recall@10 0,807 pour ≈ 0,80 ; MRR 0,678 pour ≈ 0,65, un peu sous-estimé). Écart principal : multi-textes **monte** au lieu de baisser.

## Ce qui marche

- **Le gain est surtout un gain de rang** : le recall@10 ne gagne que 0,02 (2 questions partiellement améliorées), mais le recall@5 gagne 0,07 et le MRR 0,075. Un chunk qui est exactement l'article ne dilue plus son sens avec la fin du précédent ou le début du suivant.
- **Les définitions** : Q006 (bénéficiaire effectif, rang 4 → 2) et Q007 (« sans délai », rang 3 → 1) trouvent la définition elle-même. Q027 (multi-textes, PPE) passe de 0 à 1/3 grâce à `LBC-01:art-2:def-50`.
- **Multi-textes** (Q026, Q027) : des chunks plus courts laissent de la place dans le top 10 à des articles d'autres textes. C'est l'inverse de la crainte de la prédiction (doublons d'un même texte).
- Le groupe « difficile » gagne le plus (MRR 0,587 → 0,740).

## Ce qui échoue

- **Toujours ratées** : Q005 (LBC-02 art. 8, seuil de l'art. 72 de la LU) et Q028 (LBC-01 art. 2, 3 et définition 58). Toutes deux ont 4 à 5 places du top 10 prises par des dispositions hors dispositif.
- **Synonymes** : aucun progrès du recall (0,583) ; le vocabulaire de la question n'est pas celui du texte, ce que le découpage ne change pas (piste : BM25 et glossaire, ticket 07).
- **Reculs de rang** sans perte de recall : Q009 (3 → 5), Q019 (1 → 2), Q021 (version, 4 → 9), Q023 (1 → 2).

## Places du top 10 prises par des dispositions hors dispositif

29 places sur 280 (questions notées) contre 21 pour la baseline. Sur les 30 questions, ce sont surtout des **préambules** (31 places) et des annexes (8). Le préambule entier (titre, visas, sommaire) forme maintenant un seul gros chunk qui ressemble à toutes les questions : il occupe 5 places pour Q014, Q025, Q028 et Q030. Le nettoyage (ticket 06) et l'exclusion des dispositions non citables de la recherche sont les pistes.

Indulgences : 1 « touche mince » (contre 0). Cause probable, non vérifiée question par question : une définition courte trouvée en entier compte comme touche mince (constat d’audit du ticket 04) ; ce ne serait alors pas une indulgence réelle.

## Critère de D-005

Recall@10 global en hausse (+0,021), MRR en hausse (+0,075), aucun type d'au moins 3 questions en baisse (version stable à 0,900). **Configuration acceptée** : le découpage par disposition devient la base des runs 06 à 08.
