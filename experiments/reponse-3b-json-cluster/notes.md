# Run `reponse-3b-json-cluster` (tickets 07 et 09), 2026-12-22

Variante B : `qwen2.5:3b`, sortie JSON demandée dans le prompt (`--format json`). Jeu de réglage, RTX 3090, commit `a9f2040`. Prédiction sautée à la demande de l'utilisateur.

Refus à tort : **3 sur 28** (A : 11), différence démontrée. Citations valides 46/49, exactes 22/39. **3 réponses citent un texte abrogé sans le dire** (Q009, Q013, Q022 ; A : 0). Sur les 8 questions gagnées, 5 réponses sont fausses ou à côté à la lecture. Aucun JSON invalide.

Conditions, comparaison avec les trois autres variantes, seuil et limites : [`reponse-3b-cluster`](../reponse-3b-cluster/notes.md).
