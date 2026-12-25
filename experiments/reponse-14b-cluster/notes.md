# Run `reponse-14b-cluster` (tickets 07 et 09), 2026-12-22

Variante D : `qwen2.5:14b`, prompt actuel (marqueurs `[n]`), D-048. Jeu de réglage, RTX 3090, commit `a9f2040`. Prédiction sautée à la demande de l'utilisateur.

Refus à tort : **2 sur 28** (Q005, Q028 ; A : 11), différence démontrée. Citations valides 42/43, exactes 22/32. Aucun texte abrogé cité sans le dire. 2 réponses mixtes (Q021, Q023), où les bons passages manquaient. Génération : médiane 2,2 s, p95 6,5 s.

Conditions, comparaison avec les trois autres variantes, seuil et limites : [`reponse-3b-cluster`](../reponse-3b-cluster/notes.md).
