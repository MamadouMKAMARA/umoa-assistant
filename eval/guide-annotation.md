# Guide d'annotation du jeu de questions

Ce guide dit comment écrire et annoter une question de `eval/questions.csv`. Il est publié avec le benchmark. Toute affirmation d'une question ou d'une réponse attendue vient d'un passage du corpus (`corpus/inventaire.csv`) ; en cas de doute, on ne l'écrit pas.

## 1. Colonnes à remplir

| Colonne | Contenu |
| --- | --- |
| `id` | Identifiant unique (`Q001`, …). |
| `question` | La question, telle qu'un professionnel la poserait (pas les mots exacts du texte). |
| `reponse_attendue` | La réponse de référence, courte, fidèle au texte. |
| `texte_id`, `article` | Le texte et les articles principaux, en clair (`corpus/inventaire.csv`). |
| `attendus` | Les dispositions qui portent la réponse : `texte_id:article ; texte_id:article`. Vide seulement pour un `refus`. |
| `difficulte` | Estimation libre de l'annotateur : `facile`, `moyenne`, `difficile`. |
| `notes` | Pièges, distracteurs, hésitations d'annotation. |
| `type_question` | Ce qui rend la question difficile pour la recherche (section 2). |
| `niveau` | Le raisonnement nécessaire pour répondre, de 1 à 4 (section 3). Obligatoire. |
| `jeu` | `reglage` (sert aux réglages), `test` (figé, jamais utilisé pour régler) ou `lot-textes`. |
| `origine` | `main` : écrite par une personne ; `llm-relu` : proposée par un modèle de langue puis relue et corrigée par une personne. |
| `relecteur` | Qui a relu la question et ses attendus (initiales ou pseudonyme public). |

Les deux axes sont indépendants : une question `simple` pour la recherche peut demander un raisonnement de niveau 3.

## 2. Types de question

| Type | Définition | Exemple du jeu |
| --- | --- | --- |
| `simple` | Les mots de la question se retrouvent dans la disposition. | Q001 : seuil d'identification d'un joueur de casino. |
| `synonyme` | La question emploie un autre mot que le texte. | Q003 : « ONG » ; le texte parle d'organismes à but non lucratif (LBC-02, art. 7). |
| `multi-textes` | La réponse demande des dispositions de plusieurs textes. | Q008 : l'obligation de l'art. 72 de la Loi uniforme (LBC-01) et son seuil (LBC-02, art. 8). |
| `renvoi` | La question ou le texte désigne une disposition par sa référence (numéro de texte, d'article) ; il faut résoudre la référence. | Q005 : le seuil fixé « pour l'application de l'article 72 de la Loi uniforme » (LBC-02, art. 8). |
| `version` | La réponse dépend du texte en vigueur ou d'un texte abrogé. | Q023 : ce que l'instruction n° 007-09-2017 (LBC-05, abrogée) avait remplacé. |
| `piège` | La question pousse vers une mauvaise réponse plausible. | Q018 : un passeport en anglais ; LBC-04, art. 4 permet de renoncer à la traduction pour un passeport. |
| `refus` | Le corpus ne contient pas la réponse ; l'assistant doit refuser. | Q025 : le taux directeur de la BCEAO. |

## 3. Niveaux de raisonnement (Zhao et al. 2024, arXiv 2409.14924)

| Niveau | Définition | Exemple du corpus |
| --- | --- | --- |
| 1. Fait explicite | La réponse est écrite telle quelle dans une disposition. | Q005 : LBC-02, art. 8 fixe le seuil de déclaration à « quinze millions (15.000.000) de francs CFA ». |
| 2. Fait implicite | Il faut relier deux passages ou faire une inférence courte (par exemple : un texte en abroge un autre). | Q014 : l'instruction n° 007-09-2017 n'est plus en vigueur, ce qu'on lit dans un autre texte (LBC-03, art. 21, dispositions abrogatoires). |
| 3. Raisonnement explicable | Il faut appliquer une règle écrite au cas posé (comparer un montant, une durée). | Q002 : 20 millions de FCFA en espèces, à comparer au seuil de 15 millions de LBC-02, art. 8. Q017 : une facture de quatre mois, à comparer aux « moins de trois mois » de LBC-04, art. 6. |
| 4. Raisonnement caché | La règle à appliquer n'est écrite nulle part ; il faut la déduire de la pratique. | Aucune question du jeu de réglage. Exemple de forme : juger si des opérations étalées sur plusieurs jours sont des opérations « qui apparaissent liées » (LBC-02, art. 8) : aucun texte du corpus ne donne de critère (la fenêtre « en l'espace d'une journée » de LBC-02, art. 3 ne vaut que pour l'identification). |

Règles de décision :
- Prendre le niveau du pas le plus difficile de la réponse, pas celui de la recherche.
- Hésitation entre deux niveaux : prendre le plus bas et l'écrire dans `notes`.
- Une question `refus` reçoit le niveau 1 par convention : elle éprouve la détection d'une absence, pas un raisonnement.

## 4. Choisir les dispositions attendues

- Citer la disposition qui **porte la règle**, pas celle qui la mentionne ou y renvoie. Pour un seuil fixé par LBC-02 « pour l'application de l'article 72 », le seuil est dans LBC-02, art. 8 ; l'obligation est dans LBC-01, art. 72. On cite les deux seulement si la question demande les deux.
- Ajouter une définition (`art. 2` d'un texte) seulement si la réponse en dépend (Q012 : la composition de l'organe exécutif, définie à LBC-03, art. 2).
- Pour une question `version`, citer le texte en vigueur et, si la question le demande, le texte abrogé.
- Ne pas ajouter une disposition « au cas où » : chaque attendu manqué compte comme un échec de recherche.
- Vérifier chaque attendu en relisant le passage dans le texte, pas de mémoire.

## 5. Écrire une question `refus`

- Le sujet est hors corpus mais plausible pour un juriste ou un responsable conformité du secteur (Q025 : taux directeur ; Q030 : ratio de solvabilité).
- Vérifier par une recherche dans le corpus qu'aucune disposition n'y répond, même en partie.
- Éviter les questions absurdes ou hors domaine : elles n'éprouvent pas le seuil de refus.
- `attendus` reste vide ; `niveau` vaut 1.

## 6. Origine et relecture

- `origine` = `llm-relu` dès qu'un modèle a proposé la question, même réécrite ensuite.
- Chaque question a un `relecteur` qui a relu la question, les attendus dans le texte et le niveau.
- Une question du jeu `test` ne passe jamais dans le pipeline avant que son lot soit figé.
