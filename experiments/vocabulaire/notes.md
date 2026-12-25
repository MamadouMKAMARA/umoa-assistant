# Run `vocabulaire` (D-066), 25 décembre 2026

Référence [`nettoyage-2026-12-25`](../nettoyage-2026-12-25/notes.md), plus les termes de la loi ajoutés à la question (`--vocabulary`, `corpus/vocabulaire.csv`, 55 lignes). Prédiction sautée par l'utilisateur ; l'agent attendait 2 ou 3 questions de mieux sur le recall@5.

| 28 questions | Référence | Vocabulaire | Écart, IC95 % | p | Gagnées / perdues |
| --- | --- | --- | --- | --- | --- |
| recall@5 | 0,768 | 0,792 | + 0,024 [0,000 ; + 0,071] | 1,000 | 1 / 0 |
| recall@10 | 0,807 | 0,854 | + 0,048 [0,000 ; + 0,101] | 0,250 | 3 / 0 |
| MRR | 0,684 | 0,734 | + 0,051 [− 0,012 ; + 0,140] | 1,000 | 2 / 1 |

Type `version` inchangé (0,800 ; 0,900 ; 0,629). `synonyme` : recall@10 0,583 → 0,750, recall@5 inchangé. `multi-textes` : recall@5 0,600 → 0,733.

**Verdict.** La règle écrite avant le run est respectée. Mais **aucune différence n'est démontrée**, et la table a été écrite en connaissant ces échecs : c'est un réglage, pas une preuve.

## Question par question

- **Q027** (ministre étranger) : LBC-01 art. 29, l'article sur les PPE, entre dans les 5 premiers. Seule question gagnée sur le recall@5.
- **Q009** (agence immobilière) : LBC-01 art. 3 passe du rang 4 au rang 1. La définition qui cite les agents immobiliers arrive au rang 6 : encore hors des 5 passages donnés au modèle.
- **Q004** (bijoutier) : l'attendu manquant entre dans les 10 premiers, mais le premier bon article recule du rang 2 au rang 3. L'attendu de cette question est douteux.
- **Q028** (cryptomonnaies) : pas réglée. Quatre des 10 premières places sont encore prises par des préambules, qui ne peuvent pas être cités.
- **Q012** (personnalité politique) : attendus toujours manquants, comme prévu dans D-066.

## Pour la suite

- Les préambules occupent 30 des 300 places de tête : `--citable-only`, déjà codé, est l'essai suivant logique, seul puis avec le vocabulaire.
- Seuil de refus : le plus petit meilleur score des questions répondables ne bouge pas (Q017, 0,52), le seuil de 0,50 reste donc valable selon sa règle.
- Pas mesuré : l'effet sur les réponses rédigées. L'option reste désactivée dans la ligne de commande et l'interface.
