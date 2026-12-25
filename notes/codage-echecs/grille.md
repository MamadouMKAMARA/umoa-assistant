# Grille de classement des échecs (écrite avant lecture des réponses)

Date : 23 décembre 2026. Cette grille est commitée seule, avant le classement. Toute modification ultérieure sera un commit séparé, avec sa raison.

## 1. Ce que ce travail est, et n'est pas

- C'est un **pré-codage sur le jeu de réglage** (30 questions, dont 28 ont une réponse et 2 doivent être refusées). Le ticket 16 prévoit 90 questions et reste ouvert.
- D-036 écarte une décision d'architecture prise sur les 30 questions seules. Les seuils de D-040 (un tiers des échecs de recherche dus à un renvoi) et de D-028 (15 % des échecs dus à l'extraction) sont donc calculés **à titre indicatif**.
- Personne de compétent en droit n'a relu : toute justesse sur le fond est « à confirmer ».
- Déjà connu avant d'écrire la grille, donc non aveugle : Q004 (attendu douteux, signalé), Q005 et Q028 (refus à tort du 14B), Q021 et Q023 (« Je ne sais pas » compté comme réponse), Q020 et Q023 (pertes du reranker, D-019), exemples du guide d'annotation (dont Q005 : LBC-02 art. 8 fixe un seuil « pour l'application de l'article 72 »).

## 2. Données et unités

| Mesure | Source | Unité |
| --- | --- | --- |
| Recherche | run `nettoyage` (Mac, 10 premiers) ; rangs 11 à 50 lus dans l'étape dense des runs `hybride` ou `reranker`, même index et même machine | la question, avec le détail de chaque article attendu |
| Réponse | run `reponse-14b-cluster` et **ses propres** 5 passages (D-020 : on ne mélange pas les machines) | la question |

- **Échec de recherche** : au moins un article attendu hors des 10 premiers (recall@10 inférieur à 1). C'est le dénominateur de D-040.
- **Perte avant réponse** : au moins un attendu hors des 5 premiers. Comptée à part : le modèle de réponse ne reçoit que 5 passages.
- Q025 et Q030 (à refuser) sont jugées seulement sur le refus.

## 3. Causes en recherche

La **position** de chaque attendu manquant est toujours notée : 6-10, 11-50, au-delà de 50. La **cause principale** est la première ligne du tableau qui s'applique ; les autres deviennent causes secondaires.

| Ordre | Code | Cause | Critère |
| --- | --- | --- | --- |
| 1 | `CORPUS` | Article absent ou mal extrait | L'attendu n'existe pas dans l'index, ou son texte est illisible, tronqué ou mal découpé sur le point demandé |
| 2 | `RENVOI` | Renvoi non suivi (sens strict) | B, attendu, manque ; A est dans les 10 premiers ; **le texte de A cite B** par son numéro |
| 3 | `VERSION` | Mauvaise version | L'attendu manque et un article de l'autre version (abrogée ou en vigueur) sur le même sujet est classé devant lui |
| 4 | `MULTI` | Plusieurs textes à combiner | Au moins un attendu trouvé, l'attendu manquant est dans un **autre** texte |
| 5 | `TROP-BAS` | Trouvé mais trop bas | Attendu entre les rangs 11 et 50 (6 et 10 pour la perte avant réponse) |
| 6 | `NON-TROUVE` | Non trouvé | Attendu au-delà du rang 50 |

**Renvoi au sens large** (test de sensibilité, jamais cause principale) : un lien existe dans n'importe quel sens entre l'attendu manquant et un des 10 premiers, ou la question nomme elle-même l'article ou le texte à retrouver. On note le sens : `A→B` (le passage trouvé cite l'attendu : l'ajout des articles cités le ramène) ou `B→A` (l'attendu cite le passage trouvé : il faudrait suivre le lien à l'envers).

Le **type** `renvoi` d'une question (guide d'annotation) n'est pas la **cause** `RENVOI` : une question de ce type peut échouer pour une autre raison, et l'inverse.

## 4. Réponse : verdict, puis cause

| Verdict | Critère de lecture |
| --- | --- |
| `JUSTE` | Contient tous les éléments de la réponse attendue, sans contradiction |
| `INCOMPLETE` | Rien de faux par rapport à l'attendu, mais un élément demandé manque |
| `FAUSSE` | Contredit l'attendu, ou répond à une autre question |
| `REFUS-DECLARE` | Refus enregistré par le système alors qu'une réponse existe |
| `REFUS-CACHE` | Compté comme répondu, mais le texte dit ne pas savoir **et** ne donne pas l'information principale demandée. S'il la donne quand même : `INCOMPLETE` ou `JUSTE`, avec la mention « réserve » |
| `REFUS-CORRECT` / `REPONSE-A-TORT` | Questions Q025 et Q030 seulement |

Cause principale d'une réponse qui n'est pas `JUSTE`, première ligne qui s'applique :

| Ordre | Code | Critère |
| --- | --- | --- |
| 1 | `AMONT` | Un passage nécessaire à l'élément manquant ou faux n'est pas dans les 5 reçus ; on reporte alors la cause de recherche (section 3, critères appliqués aux 5 passages reçus) |
| 2 | `REFUS-A-TORT` | Le passage est fourni et le modèle refuse, de façon déclarée ou cachée |
| 3 | `VERSION-REP` | Le texte abrogé est présenté comme en vigueur, ou l'inverse |
| 4 | `LECTURE` | Bon passage fourni, réponse fausse ou incomplète |

La **mauvaise citation** (`CITATION`) se note en plus, même sur une réponse juste : l'affirmation porte un article qui ne la contient pas. Elle devient cause principale seulement si c'est le seul défaut.

## 5. Question ou réponse attendue douteuse

`DOUTEUX` est un drapeau posé à part, avec sa raison (attendu en trop, attendu manquant, réponse attendue discutable). Il devient la cause principale seulement si l'échec disparaît en corrigeant l'attendu. Tous les totaux sont donnés **avec et sans** les questions douteuses. `eval/questions.csv` n'est pas modifié.

## 6. Refus cachés dans les autres runs

Même critère `REFUS-CACHE` sur les trois runs 3B de la machine à GPU, et sur `reponse` (Mac) à part. Seul le refus est relu dans ces runs, pas la justesse.

## 7. Recodage à froid

Un relecteur automatique sans accès au premier codage recode, avec cette grille et des fiches sans étiquettes, tous les échecs et quelques réussites. L'accord est donné en n/N, avec les désaccords. **Ce n'est pas un second lecteur humain.**
