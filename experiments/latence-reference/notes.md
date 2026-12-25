# Run `latence-reference` (ticket 05, D-029)

Latence de référence par étape, avant tout changement du pipeline. Prédiction sautée à la demande de l'utilisateur. Aucun objectif de latence n'est fixé ici.

- **Configuration** : `python -m src.eval.answers latence-reference --jeu reglage` ; 30 questions du jeu de réglage ; configuration par défaut (dense `bge-m3`, index `bge-m3-dispositions-nettoyage`, k = 5, `qwen2.5:3b`), sans cache ni reranker.
- **Machine** : Apple M1, 8 Go, macOS 26.3, Ollama 0.40.14 (démarré pour le run, aucun autre modèle chargé), Python 3.13.5. Swap déjà à 5,5 Go au départ (5,7 Go à la fin) : état mémoire pas tout à fait propre, à noter pour toute comparaison.
- **Durée totale** : 14 min 8 s.

| Étape | p50 | p95 | n |
| --- | --- | --- | --- |
| Recherche dense (embedding de la question compris) | 0,12 s | 6,24 s | 30 |
| Génération | 25,0 s | 43,9 s | 30 |

- **Étape dominante : la génération.** En médiane, elle pèse environ 99,5 % du temps d'une question (25,0 s contre 0,12 s), au-delà des 80 % de D-029.
- Le p95 de la recherche dense (6,2 s) vient probablement du chargement de `bge-m3` par Ollama, qui alterne avec `qwen2.5:3b` sur 8 Go. Ce n'est pas vérifié question par question (voir `traces.jsonl`).
- Les scores de réponse (10 refus à tort sur 28, citations 31/31 valides) recoupent le run `reponse` du ticket 10. Ce ne sont pas l'objet de ce run.
