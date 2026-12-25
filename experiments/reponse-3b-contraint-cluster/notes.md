# Run `reponse-3b-contraint-cluster` (tickets 07 et 09), 2026-12-22

Variante C : `qwen2.5:3b`, décodage contraint par le schéma JSON (`--format json-contraint`). Jeu de réglage, RTX 3090, commit `a9f2040`. Prédiction sautée à la demande de l'utilisateur.

Refus à tort : **2 sur 28** (A : 11), différence démontrée. Citations valides 48/54, exactes 23/42. **4 réponses citent un texte abrogé sans le dire** (Q009, Q013, Q022, Q028 ; A : 0). Le texte rendu est identique à celui de B sur 24 questions sur 30 : B ne produisait déjà aucun JSON invalide, la contrainte apporte donc peu ici.

Conditions, comparaison avec les trois autres variantes, seuil et limites : [`reponse-3b-cluster`](../reponse-3b-cluster/notes.md).
