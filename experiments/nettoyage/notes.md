# Run `nettoyage` (ticket 06 de la phase 2), 2026-11-10

Run `dispositions` (un chunk par disposition, `bge-m3` dense, k = 10) plus le nettoyage des pages avant le découpage (`src/ingest/cleaning.py`) :

- **numéros de page seuls sur une ligne** : 176 lignes retirées (LBC-01 : 137, dont 53 renvois du sommaire ; LBC-02 : 2 ; LBC-03 : 13 ; LBC-04 : 13 ; LBC-05 : 11 ; LBC-06 : 0) ;
- **papier à en-tête** de la page 1 (adresse, BP, téléphone, courriel) : 5, 4 et 4 lignes dans LBC-03, LBC-04 et LBC-05.

L'index `indexes/bge-m3-dispositions-nettoyage/` compte 440 chunks, comme celui du run 05. Les nombres d'articles, d'annexes et de définitions ne changent pas, et aucun texte n'est écarté. Les intervalles d'articles du score sont calculés sur les mêmes pages nettoyées. Comparé à `dispositions` ; l'avertissement « chunking diffère » est attendu.

## Prédit contre obtenu

| Groupe | n | recall@10 05 → obtenu | recall@5 | MRR | Prédiction |
| --- | --- | --- | --- | --- | --- |
| **Global** | 28 | 0,807 → **0,807** | 0,768 → 0,768 | 0,678 → **0,684** | ≈ 0,81 ; MRR ≈ 0,68 (± 0,01) |
| simple | 9 | 1,000 → 1,000 | 1,000 → 1,000 | 0,833 → 0,833 | inchangé |
| synonyme | 6 | 0,583 → 0,583 | 0,583 → 0,583 | 0,492 → 0,500 | inchangé |
| multi-textes | 5 | 0,717 → 0,717 | 0,600 → 0,600 | 0,683 → 0,700 | inchangé |
| version | 5 | 0,900 → 0,900 | 0,800 → 0,800 | 0,622 → 0,629 | inchangé |
| piège | 2 | 1,000 → 1,000 | | 1,000 → 1,000 | (moins de 3 questions : pas de conclusion) |
| renvoi | 1 | 0,000 → 0,000 | | 0,000 → 0,000 | (moins de 3 questions : pas de conclusion) |
| facile | 7 | 0,857 → 0,857 | 0,857 → 0,857 | 0,643 → 0,643 | |
| moyenne | 13 | 0,808 → 0,808 | 0,769 → 0,769 | 0,659 → 0,665 | |
| difficile | 8 | 0,760 → 0,760 | 0,688 → 0,688 | 0,740 → 0,750 | |

La prédiction est juste sur tous les points : aucun recall ne bouge, et le MRR ne gagne que 0,006, dans la marge de ± 0,01.

## Ce qui change

Seules 3 questions sur 30 changent, et uniquement de rang, d'une ou deux places :

| Question | Type | Attendus | Rang du premier bon chunk |
| --- | --- | --- | --- |
| Q008 | multi-textes | LBC-01:72 ; LBC-02:8 | 4 → 3 |
| Q009 | synonyme | LBC-01:2 ; LBC-01:3 | 5 → 4 |
| Q021 | version | LBC-03:3 ; LBC-05:3 | 9 → 7 |

Q021 regagne 2 des 5 places perdues au run 05 (4 → 9). Le nettoyage de LBC-03 et LBC-05 y est probablement pour quelque chose (non vérifié chunk par chunk).

## Places du top 10 prises par des dispositions hors dispositif

28 places sur 280, contre 29 au run 05 (prédit : environ 29). Le nettoyage ne règle pas le problème du préambule. Le préambule reste un gros chunk de titre, de visas et de sommaire, qui ressemble à toutes les questions. Retirer les 53 renvois de page du sommaire de LBC-01 ne change pas son sens. La piste restante est d'exclure les dispositions non citables de la recherche, ou de les traiter à part.

Indulgences : 1 « touche mince », comme au run 05.

## Critère de D-005

Recall@10 global stable (0,807), MRR en légère hausse (+0,006), aucun type d'au moins 3 questions en baisse (version stable à 0,900). **Configuration acceptée** : le nettoyage reste activé pour les runs 07 et 08. Il coûte peu (une étape sur les pages) et rend le texte des chunks plus propre pour la génération (ticket 09) : l'article premier de LBC-03 ne contient plus l'adresse de la BCEAO.

## Leçon

L'inspection avait raison : le bruit retiré était trop mince pour déplacer des vecteurs de 1 024 dimensions construits sur des articles entiers. Le prochain gain viendra du vocabulaire (BM25, ticket 07) et du reclassement (reranker, ticket 08), pas de la propreté du texte.
