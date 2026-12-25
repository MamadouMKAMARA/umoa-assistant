# Run `reponse-3b-cluster` et comparaison des quatre variantes (tickets 07 et 09), 2026-12-22

Variante A, la référence : `qwen2.5:3b`, prompt actuel (marqueurs `[n]`). Cette note porte aussi la comparaison avec B, C et D (D-038).

- **Conditions** : jeu de réglage (30 questions, dont 28 à répondre), index `bge-m3-dispositions-nettoyage`, k = 5, température 0. Deux jobs (A et D, puis B et C) sur la même machine, RTX 3090, même commit `a9f2040`, `git_dirty: false`. Les quatre runs sont comparables (D-020). Le run `reponse` du Mac (10 refus à tort) ne l'est pas : autre matériel.
- **Prédiction** : sautée à la demande de l'utilisateur.

## Refus à tort

| Variante | Refus à tort sur 28 | IC à 95 % (Wilson) | Écart avec A (IC à 95 %, bootstrap apparié) | p (signes) | Gagnées / perdues |
| --- | --- | --- | --- | --- | --- |
| A. 3B, prompt actuel | 11 (39 %) | 24 % à 58 % | | | |
| B. 3B, JSON demandé | 3 (11 %) | 4 % à 27 % | − 29 points [− 46 ; − 14] | 0,008 | 8 / 0 |
| C. 3B, décodage contraint | 2 (7 %) | 2 % à 23 % | − 32 points [− 50 ; − 14] | 0,004 | 9 / 0 |
| D. 14B, prompt actuel | 2 (7 %) | 2 % à 23 % | − 32 points [− 54 ; − 11] | 0,012 | 10 / 1 |

Différence démontrée pour les trois (D-037, D-043), et encore avec un seuil divisé par trois pour trois comparaisons (0,017). Aucune des trois n'a été comparée aux deux autres. Les 2 questions hors corpus sont refusées dans les quatre runs.

## Qualité de ce qui est répondu

| Variante | Réponses mixtes | Citations valides | Citations exactes | Abrogé non signalé | Génération, médiane |
| --- | --- | --- | --- | --- | --- |
| A | 6 | 29/29 (100 %) | 14/18 (78 %) | 0 | 0,7 s |
| B | 0 | 46/49 (94 %) | 22/39 (56 %) | **3** | 0,9 s |
| C | 0 | 48/54 (89 %) | 23/42 (55 %) | **4** | 0,7 s |
| D | 2 | 42/43 (98 %) | 22/32 (69 %) | 0 | 2,2 s |

**Lecture des réponses gagnées** (par l'agent, comparées à `reponse_attendue` ; provisoire, à relire par l'utilisateur ; ce n'est pas une mesure) :

| Variante | Gagnées | Justes | Partielles | Fausses ou à côté | « Je ne sais pas » |
| --- | --- | --- | --- | --- | --- |
| B | 8 | 3 (Q003, Q008, Q016) | 0 | 5 (Q009, Q012, Q013, Q022, Q023) | 0 |
| C | 9 | 3 (Q003, Q008, Q016) | 1 (Q028) | 5 (Q009, Q012, Q013, Q022, Q023) | 0 |
| D | 10 | 5 (Q003, Q008, Q013, Q016, Q022) | 3 (Q009, Q012, Q027) | 0 | 2 (Q021, Q023) |

Exemple, Q022 (« un agréé de change manuel doit-il faire examiner son système d'information chaque année ? ») : B et C donnent la règle annuelle de LBC-05, texte abrogé, sans le dire. D répond non, tous les trois ans, avec LBC-03, art. 15.

## Lecture

- **Le format explique bien les refus du 3B** : 7 des 11 refus à tort de A sont des oublis de citer, et ils disparaissent en JSON.
- **Mais le JSON transforme surtout des refus en réponses fausses.** Le petit modèle recopie un passage proche au lieu de répondre. Pour un assistant réglementaire, une règle abrogée présentée comme en vigueur est pire qu'un refus.
- **Le 14B baisse autant les refus sans ce défaut**, pour une génération environ 3 fois plus lente sur le même GPU. Il ne tient pas sur le Mac de 8 Go.
- Compter les refus à tort seuls aurait conduit à choisir C : il faut un contrôle de la justesse (juge, ticket 15).

## Seuil de refus

Règle de calibrage inchangée (plus petit meilleur score des questions qui ont une réponse, moins 0,01, arrondi vers le bas) : Q017 a 0,5196, donc **seuil 0,50**, comme avant. La recherche est la même pour les quatre variantes, le seuil aussi. Il ne refuse toujours rien : Q030 (0,5388) et Q025 (0,5537) sont au-dessus de Q017. Les questions hors corpus sont arrêtées par l'abstention du LLM. Seuil calibré et observé sur les mêmes questions, donc provisoire.

## Limites

28 questions, jeu de réglage déjà utilisé pour régler le système ; un seul tirage par variante (température 0) ; justesse lue, pas mesurée.
