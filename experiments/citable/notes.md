# Run `citable` (D-067), 25 décembre 2026

Référence [`nettoyage-2026-12-25`](../nettoyage-2026-12-25/notes.md), sans les 6 préambules (`--citable-only`). Prédiction sautée par l'utilisateur.

**Résultat : aucun score ne change** (recall@5 0,768 ; recall@10 0,807 ; MRR 0,684 ; 0 question gagnée, 0 perdue).

Ce n'est pas un défaut du filtre, vérifié sur les traces : 9 listes sur 30 changent, sans aucun préambule restant. Mais aucun préambule n'était placé devant un bon article, et les places libérées ne font entrer aucun article attendu.

**Verdict selon la règle de D-067 : refusé**, le recall@5 ne monte pas.

Ce que ces scores ne voient pas : 21 des 150 passages donnés au modèle de réponse (30 questions, 5 passages) étaient des préambules, qu'il n'a pas le droit de citer. L'effet sur les réponses n'est pas mesuré. Seuil de refus : le meilleur score des deux questions hors corpus baisse (Q025 0,553 → 0,524 ; Q030 0,539 → 0,519), au niveau de la plus basse question répondable (Q017, 0,520), sans les séparer.
