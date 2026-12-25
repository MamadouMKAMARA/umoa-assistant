# Run `reponse` (ticket 10 de la phase 2), 2026-12-18

Premier run de réponse : les 30 questions de `eval/questions.csv` passent par toute la chaîne de la référence `nettoyage` (index `bge-m3-dispositions-nettoyage`, recherche dense, k = 5), le refus par seuil, puis `qwen2.5:3b` (Ollama, température 0, `num_ctx` 8192) et la vérification des citations (D-017). Mac M1, 8 Go. Commande : `python -m src.eval.answers reponse --calibrate --hypothesis "…"`.

**Prédiction** : sautée à la demande de l'utilisateur.

**`git_dirty: true`** : le code mesuré est exactement le commit `f3f43b0`. L'écart vient de deux notes de travail locales, hors code, non publiées.

## Seuil

Calibrage : plus petit meilleur score dense des 28 questions qui ont une réponse = 0,5196 (Q017), moins 0,01, arrondi vers le bas au centième : **seuil 0,50** (provisoire, `config.yaml`).

Q030 (0,539) et Q025 (0,553) ont un meilleur score **au-dessus** de Q017 : sur ce jeu, aucun seuil sur le score dense ne peut refuser les deux questions hors corpus sans refuser une question qui a une réponse. Le seuil ne refuse donc rien (0 refus `aucune disposition pertinente`).

## Résultats (`metrics.json`, `per_question.csv`)

| Mesure | Valeur |
| --- | --- |
| Refus corrects | **2 sur 2** (Q025, Q030), tous deux par `abstention du LLM` |
| Réponses à tort (réponse à une question à refuser) | 0 |
| Refus à tort | **10 sur 28** (36 %) |
| Réponses gardées | 18 sur 28 |
| Part de citations valides | **31 sur 31** marqueurs émis (100 %) |
| Durée de génération | médiane 21,2 s ; P95 40,4 s |

Refus à tort par motif : `réponse vide` 6, `abstention du LLM` 3, `citations invalides` 1.

| Type | Refus à tort | Questions et motif |
| --- | --- | --- |
| simple | 2 sur 9 | Q001, Q016 : réponse vide |
| synonyme | 3 sur 6 | Q003 : réponse vide ; Q012 : citations invalides ; Q028 : abstention |
| multi-textes | 2 sur 5 | Q010 : réponse vide ; Q027 : abstention |
| version | 2 sur 5 | Q023 : réponse vide ; Q021 : abstention |
| piège | 1 sur 2 | Q013 : réponse vide |
| renvoi | 0 sur 1 | |

## Lecture

- **Les citations émises sont toutes valides**, mais le LLM en émet peu : 31 marqueurs pour 30 questions, souvent un seul par réponse. « Valide » veut dire « désigne un passage fourni et citable », pas « appuie l'affirmation » (fidélité, phase 3).
- **Le premier problème est le format de sortie, pas la recherche** : 6 des 10 refus à tort sont des sorties réduites à « [1] » (motif `réponse vide`), comme à l'essai du ticket 09 ; sur Q012, le LLM a recopié l'en-tête du passage (« [LBC-01, art. 29, en vigueur] ») au lieu du marqueur `[n]`, d'où 0 marqueur et `citations invalides`.
- **Les 3 abstentions à tort tombent sur des questions où la recherche échoue déjà** (Q021, Q027, Q028 : recall@10 de 0,5, 0,33 et 0 dans le run `nettoyage`) : le LLM s'abstient faute de bons passages. Ce sont des échecs de recherche, pas de génération.
- **Le seuil sur le score dense ne sépare pas les questions hors corpus** : il faudra un autre signal (score du reranker, écart entre candidats, ou plus de questions `refus` pour régler) ; à traiter en phase 3 sur un jeu de réglage séparé.

## Suites

- Expérience de format de sortie (prompt, JSON, ou modèle plus gros sur une machine à GPU), avec prédiction : c'est elle qui peut récupérer la plupart des 10 refus à tort.
- Phase 3 : plus de questions `refus`, seuil réglé sur un jeu de réglage séparé, fidélité par juge LLM.
