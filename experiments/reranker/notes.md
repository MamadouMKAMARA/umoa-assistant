# Run `reranker` (ticket 08 de la phase 2), 2026-11-13

Run `nettoyage` + cross-encodeur `BAAI/bge-reranker-v2-m3` (révision `953dc6f`, fp16 sur MPS, 512 tokens, troncature `longest_first`, lots de 16) qui reclasse les 50 premiers candidats denses ; 10 gardés. Commandes : commits `c3b2eba` et `4efcfff`.

```bash
.venv/bin/python -m src.eval.run --dense reranker --rerank --index-dir indexes/bge-m3-dispositions-nettoyage --rerun-of nettoyage --hypothesis "…"
```

## Prédit contre obtenu

| | Prédit (utilisateur) | `nettoyage` | `reranker` |
| --- | --- | --- | --- |
| recall@10 | peu changé (≈ 0,81) | 0,807 | **0,824** |
| recall@5 | — | 0,768 | 0,815 |
| MRR | ≈ 0,78 | 0,684 | **0,748** |

Sens juste sur les deux métriques ; gain de MRR surestimé (+ 0,10 prédit, + 0,064 obtenu). Par type, Q005 et durée n'étaient pas prédits.

| Type (n) | recall@10 avant → après | MRR avant → après |
| --- | --- | --- |
| simple (9) | 1,000 → 1,000 | 0,833 → 0,815 |
| synonyme (6) | 0,583 → 0,667 | 0,500 → 0,617 |
| multi-textes (5) | 0,717 → 0,717 | 0,700 → **0,900** |
| version (5) | 0,900 → **0,700** | 0,629 → 0,640 |
| piège (2) | 1,000 → 1,000 | 1,000 → 1,000 |
| renvoi (1) | 0,000 → 1,000 | 0,000 → 0,200 |

`by_stage.dense` est identique au global de `nettoyage` (contrôle de l'audit) : l'écart vient du seul reranker.

## Ce qui change, question par question

- Gagnées : Q004 (synonyme), Q005 (renvoi, référence exacte, rang 5, sans BM25), Q008 (multi-textes : LBC-01 art. 72 passe du rang dense 24 au rang 3).
- Perdues : Q020 (multi-textes, LBC-01 art. 122) et Q023 (version, LBC-05 art. 15). Les deux articles étaient au **rang 2** de la recherche dense ; aucun n'est tronqué (268 et 75 tokens).

## Diagnostic des deux pertes (2026-11-13, reranker rejoué sur les 50 candidats denses)

Les scores rejoués sont identiques à ceux du run (calcul reproductible).

- **Q023** (« Quel texte l'instruction n° 007-09-2017 avait-elle remplacé ? ») : LBC-05 art. 15 tombe au rang 15 du reranker (score − 5,11). Des 14 candidats placés au-dessus, **5 sont des préambules** (LBC-05, 03, 04, 02, 06 ; non citables), dont celui de LBC-05 au rang 1 (score 2,20). Sans les dispositions non citables, l'article serait au rang 10 : de justesse dans le top 10. Les préambules citent les textes visés, ce qui attire une question sur un texte remplacé.
- **Q020** (liste des bénéficiaires effectifs différente du registre) : LBC-01 art. 122 tombe au rang 14 (score − 3,02) ; **aucun** des 13 candidats au-dessus n'est non citable. C'est une vraie erreur du reranker : l'article 122 crée le registre (l'autorité compétente le met en place) et ne parle pas de l'obligation de la banque ; la question ne le vise qu'à travers un renvoi.
- Même attraction des préambules ailleurs : pour Q005, le préambule de LBC-02 est au rang 1 du reranker et celui de LBC-06 au rang 3.

## Coût

- Reranker : 18,8 s par question (médiane ; p95 de la recherche complète 22,6 s), contre 0,14 s pour la recherche dense. Mémoire saturée pendant le run (5,6 Go de swap, Ollama et le reranker chargés ensemble) : la durée est gonflée, à remesurer sur une machine moins chargée.
- 182 candidats tronqués sur 1 500 (12 %), contre 24 chunks sur 440 (5 %) dans le corpus : les chunks longs sont plus souvent candidats.
- Places du top 10 prises par des dispositions hors dispositif : 26 (28 au run `nettoyage`).

## Critère de D-005

Un changement est annulé si le recall@10 d'un type d'au moins 3 questions baisse. Le type `version` (5 questions) passe de 0,900 à 0,700 : le run est **refusé** (D-019), comme le run `hybride` (D-018). La référence reste `nettoyage`.

## Leçon

Leçon (utilisateur, complétée) : j'ai surestimé l'effet du reranker sur le MRR. Une partie de la marge était déjà prise (simple 0,83 et piège 1,00 en MRR) : le gain se concentre sur multi-textes (0,70 → 0,90) et synonyme. Le reranker remonte aussi les préambules, qui citent beaucoup de textes, et ils prennent des places en tête (Q005, Q023). Prochaine fois : prédire le gain type par type selon la marge de chacun, et se demander ce qui pourrait passer devant les bons articles.
