# Spécification

Version 0.3 (25 décembre 2026). Les sections 1 à 4 disent ce qui est visé ; la section 5 dit ce que fait vraiment le code.

## 1. Utilisateurs visés

| Utilisateur | Ce qu'il cherche | Exemple de question |
| --- | --- | --- |
| Responsable conformité d'une banque | L'obligation exacte et sa source | « Quelles vérifications avant d'ouvrir un compte à une PPE ? » |
| Analyste à la BCEAO ou à la Commission Bancaire | Retrouver vite un article et ses renvois | « Quel texte fixe les conditions d'agrément d'un établissement de crédit ? » |
| Fintech ou établissement de paiement | Savoir quelles règles s'appliquent à lui | « Un établissement de monnaie électronique doit-il respecter ce ratio ? » |
| Évaluateur ou jury (démo) | Voir un système fiable et explicable | Toute question, avec la citation vérifiable |

## 2. Exigences fonctionnelles

### V1 : textes réglementaires

1. Répondre en français à une question en langage naturel.
2. **Citer chaque affirmation** : texte (type, numéro, date) et article.
3. Afficher l'extrait cité, pour vérification.
4. **Refuser de répondre** quand aucune disposition pertinente n'est trouvée, plutôt qu'inventer.
5. Signaler le statut du texte cité (en vigueur, abrogé).
6. Filtrer par émetteur, type de texte et assujettis visés (**prévu, pas fait**).
7. Quand plusieurs textes couvrent le même sujet, les citer tous.

### V2 : statistiques

1. Traduire une question chiffrée en requête SQL sur les statistiques publiques.
2. Afficher la requête et la source des données.
3. Refuser une question hors du périmètre des données.

### V3 : routeur

1. Décider si une question porte sur les textes, les chiffres ou les deux.
2. Combiner les deux réponses en une seule, avec leurs sources respectives.

## 3. Exigences non fonctionnelles

- **Souveraineté** : modèles open-source exécutables en local ; aucun envoi de données vers une API externe dans la configuration de démo.
- **Traçabilité** : chaque réponse est reliée aux chunks utilisés et aux versions de l'index et du modèle.
- **Reproductibilité** : l'évaluation se relance en une commande et produit un rapport daté.
- **Coût** : doit tourner sur une machine personnelle (GPU grand public ou CPU) ; testé sur un Mac M1 de 8 Go, avec `qwen2.5:3b`.

## 4. Données

### Sources

| Source | Contenu | Accès |
| --- | --- | --- |
| bceao.int, « Divers publications » | Recueil des textes légaux et réglementaires (2 volumes, par chapitres en PDF) | Téléchargement manuel |
| cb-umoa.org | Instructions et circulaires de la Commission Bancaire | Téléchargement manuel |
| bceao.int | Notes d'information trimestrielles (liste des textes adoptés) | Téléchargement manuel |
| edenpub.bceao.int | Statistiques et annuaires (V2) | Tableaux HTML, téléchargés par `src.stats.download` (D-054) |

### Modèle de données d'un chunk

| Champ | Description |
| --- | --- |
| `chunk_id` | Identifiant du chunk : `unit_id#n` (D-015) |
| `unit_id` | Identifiant de la disposition : `texte_id:art-N`, `texte_id:art-N:def-M`, `texte_id:annexe-K`, `texte_id:preambule` (D-015) |
| `content_sha` | Empreinte du texte du chunk |
| `terme` | Terme défini, pour une disposition de type définition ; vide sinon |
| `citable` | Faux pour le préambule, vrai sinon |
| `texte_id` | Renvoie à une ligne de `corpus/inventaire.csv` |
| `emetteur` | BCEAO, Commission Bancaire, Conseil des Ministres UMOA, Commission UEMOA… |
| `type_texte` | Règlement, loi uniforme, décision, instruction, circulaire |
| `numero`, `date` | Numéro et date du texte |
| `statut` | En vigueur, abrogé, modifié : **pas stocké dans le chunk**, lu dans le registre (`corpus/inventaire.csv`) au moment de la requête (D-016) |
| `chemin` | Titre > chapitre > section > article |
| `articles` | Numéros des articles recouverts par le chunk (liste, vide hors dispositif) |
| `parties` | Parties du texte recouvertes : `préambule`, `dispositif`, `annexe` (liste) |
| `assujettis` | Banques, SFD, EME, établissements de paiement… |
| `renvois` | Textes et articles cités (visas, renvois internes) |
| `texte` | Le contenu de l'article ou de l'alinéa, nettoyé |
| `pages` | Pages du PDF d'origine recouvertes par le chunk (liste) |

## 5. Architecture cible (V1 à V3)

Fixée à l'atelier « architecture cible » du 8 novembre 2026 (D-015, D-016, D-017). Elle fixe les blocs et leurs contrats ; les composants (BM25, fusion, reranker, modèles, seuils) restent choisis par l'évaluation (D-005).

### Ce que fait le code (relu le 25 décembre 2026)

```
PRÉPARATION
  PDF ─► [1 Extraction (+ OCR)] ─► nettoyage ─► [2 Structuration] ─► [3 Découpage] ─► [4 Index dense bge-m3]
  Tableaux EDEN ─► chargement ─► valeurs douteuses écartées (D-057) ─► base SQLite en lecture seule

QUESTION ─► interface locale (src/app) ou ligne de commande ─► [11 Routeur] par règles, sans modèle
   │
   ├─► TEXTES :   [5 Recherche] 5 passages ─► [7 Seuil] ─► [8 Génération] modèle local ─► [9 Vérification]
   │                 [0 Registre] corpus/inventaire.csv : statut lu au moment de la question
   │
   └─► CHIFFRES : lecture de la question par règles ─► [10] requête SQL ─► contrôles ─► valeur relue dans la base
   │
   ▼
[12 Combinaison] parties côte à côte ─► RÉPONSE avec sa source, ou REFUS avec son motif ─► [13 Trace]
```

| État | Composants |
| --- | --- |
| Fait et utilisé | Blocs 0 à 5, 7 à 13, interface locale |
| Fait, sans effet mesuré | [7] Seuil de refus à 0,50 : aucun refus sur les 30 questions de réglage. Les refus viennent du modèle (abstention) ou de la vérification des citations |
| Testé puis refusé, gardé pour les évaluations | BM25 et fusion (D-018), [6] reclassement (D-019), retrait des préambules (D-067) |
| Mesuré sur le jeu de réglage, désactivé (gain non démontré) | Vocabulaire de la loi ajouté à la question (D-066) |
| Prévu | Retours des utilisateurs (le champ `retour` des traces reste vide) ; filtres par émetteur, type et assujettis (exigence V1-6) |
| Gelé | Graphe des renvois, jusqu'aux 90 questions (D-052) |

**Limite à connaître** (exigence V1-2) : une réponse est gardée dès qu'une de ses phrases a une citation valide ; les phrases sans source sont signalées, pas retirées. Sur les 30 questions de réglage, 7 réponses gardées sur 26 en contiennent au moins une avec `qwen2.5:14b`, 9 sur 17 avec `qwen2.5:3b` (runs de la machine à GPU). La vérification ne contrôle pas le sens.

### Les contrats

| Bloc | Entrée | Sortie |
| --- | --- | --- |
| 0 Registre | `corpus/inventaire.csv` | statut, `remplace_par`, dates par `texte_id` ; test de cohérence au démarrage (D-016) |
| 1 Extraction | PDF + `texte_id` | pages `{texte_id, page, text, ocr}` |
| 2 Structuration | pages | dispositions `{unit_id, texte_id, partie, article, terme, citable, intitule, numero_attribue, texte, pages}` ; un texte n'est indexé que si le nombre d'articles repérés égale `nb_articles` de l'inventaire (D-015) |
| 3 Découpage | dispositions | chunks `{chunk_id = unit_id#n, content_sha, …}` (modèle de données, section 4) |
| 4 Indexation | chunks | index, avec les empreintes des chunks et du modèle |
| 5-6 Recherche, reclassement | question, filtres | candidats `{chunk_id, unit_id, texte_id, articles, scores: {dense, bm25, fused, rerank}, ranks}` ; chaque étape garde les scores des précédentes ; pipeline décrit dans `config.yaml` |
| 7 Refus | candidats | décision et motif (`seuil`) ; seuil réglé par l'évaluation |
| 8 Génération | question, chunks retenus, registre | affirmations, chacune avec ses `unit_id` cités ; le LLM peut s'abstenir (motif `abstention du LLM`) |
| 9 Vérification | affirmations, chunks donnés au LLM | citation valide si la disposition citée était dans le contexte et est citable ; sortie vide → refus (motif `réponse vide`) ; « [1] » seul ou texte sans marqueur → refus (motif `oubli de citer`, D-046) ; JSON invalide → refus (motif `JSON invalide : …`, D-046) ; aucune citation valide → refus (motif `citations invalides`) ; affirmation sans citation → avertissement ; abrogé cité → statut affiché |
| 10-12 NL2SQL, routeur, combinaison | question | enveloppe de réponse (détail des sources V2 fixé en phase 4) |
| 13 Trace | chaque appel | une ligne JSON versionnée (`schema_version`) |

**Enveloppe de réponse**, commune à V1, V2 et V3 : `trace_id`, `module` (`textes`, `chiffres`, `mixte`), `refus` (`oui`, `motif`), `texte`, `affirmations` (`texte`, `citations`), `sources` (V1 : `{unit_id, texte_id, article, statut, remplace_par, extrait}`), `verification`.

**Trace** : question ; versions (`git_commit`, empreintes de l'index, de l'inventaire, des modèles, du prompt, de la configuration) ; pour chaque étape, ses candidats, ses scores et sa durée en ms ; prompt complet ; sortie brute du LLM ; décision de refus ; vérification ; enveloppe ; champ `retour`. La même pour l'évaluation et la démo ; non versionnée dans git (D-010).

### Ce qu'on mesure à chaque bloc

| Bloc | Mesure |
| --- | --- |
| 1 Extraction | Pages passées à l'OCR, caractères par page |
| 2 Structuration | Articles repérés contre l'inventaire ; définitions repérées |
| 3 Découpage | Taille des chunks ; part des dispositions découpées en plusieurs chunks |
| 5-6 Recherche | recall@k et MRR par étape (avant et après fusion, avant et après reranker) |
| 7 Refus | Refus corrects, refus à tort |
| 8-9 Génération | Fidélité, précision des citations, abrogé présenté comme en vigueur (phases 2-3, `rag-eval`) |
| 10 NL2SQL | Exactitude de la réponse chiffrée (phase 4) |
| 11 Routeur | Routage correct (phase 5) |
| Tous | Durée par étape ; P95 notée dans `metrics.json` dès la phase 2 ; cible fixée en phase 6 |

### Les deux boucles de rétroaction

- **Développement** : évaluation en une commande → dossier de run → analyse des échecs par type de question et par étape (« première étape qui perd l'article attendu ») → modification → nouveau run, avec prédiction (règle 8) et critère de retour en arrière (D-005).
- **Utilisateur** (phase 6) : retour `{trace_id, pouce, commentaire}` ; revue hebdomadaire qui propose de nouvelles questions de test, avec articles attendus vérifiés à la main.

### Ce qui reste ouvert (tranché par l'évaluation)

Seuil de découpage d'une disposition en plusieurs chunks ; nettoyage ; BM25 et méthode de fusion ; reranker et son modèle ; seuil de refus ; expansion de requête par le glossaire ; filtrer ou pénaliser les abrogés ; marqueurs ou JSON pour les citations ; graphe des renvois et recherche multi-étapes (décision de phase 3).

## 6. Évaluation

| Niveau | Métrique | Ce qu'elle mesure |
| --- | --- | --- |
| Recherche | Recall@k, MRR, nDCG | Le bon article est-il retrouvé, et à quel rang ? |
| Génération | Fidélité | La réponse s'appuie-t-elle uniquement sur les chunks récupérés ? |
| Citations | Exactitude des citations | Les articles cités sont-ils les bons ? |
| Refus | Taux de refus correct | Le système refuse-t-il quand il le faut, et seulement alors ? |

Le jeu de test vit dans `eval/questions.csv`. La colonne `type_question` prend une des valeurs suivantes, qui servent à ventiler les scores :

| Valeur | Ce que la question teste |
| --- | --- |
| `simple` | La réponse est dans un seul article, avec le vocabulaire du texte (y compris définitions, listes, cas pratiques directs) |
| `renvoi` | La question cite une référence exacte (« article 72 de la Loi uniforme ») : teste la recherche lexicale |
| `multi-textes` | La réponse exige de combiner plusieurs textes (par exemple loi + décision qui fixe le seuil) |
| `synonyme` | La question utilise un mot absent du texte (« ONG », « bijoutier », « crypto ») : teste la recherche sémantique et le glossaire |
| `version` | La réponse dépend du statut des textes (en vigueur ou abrogé), ou de la chaîne d'abrogations |
| `piège` | Une disposition proche donne une mauvaise réponse (autre assujetti, exception à une règle) |
| `refus` | Le corpus ne contient pas la réponse, en tout ou en partie : le système doit le dire |

Une question peut citer plusieurs textes sans être `multi-textes` : une question `version` cite aussi le texte abrogé, comme distracteur.

### Schéma de `eval/questions.csv`

Colonnes, dans l'ordre : `id`, `question`, `reponse_attendue`, `texte_id`, `article`, `attendus`, `type_question`, `difficulte`, `notes`, puis les quatre colonnes de la phase 3 (ticket 01) :

| Colonne | Contenu | Valeurs permises |
| --- | --- | --- |
| `attendus` | Couples `texte_id:article` séparés par « ; » (`id` de `corpus/inventaire.csv`, article en nombre entier) | Vide seulement pour un `refus` |
| `jeu` | Jeu auquel la question appartient (D-024) | `reglage`, `test`, `lot-textes` |
| `niveau` | Niveau de raisonnement (D-026, Zhao et al. 2024) | `1`, `2`, `3`, `4` (obligatoire depuis le ticket 06 ; voir `eval/guide-annotation.md`) |
| `origine` | Qui a écrit la question (D-034) | `main` (écrite à la main), `llm-relu` (générée par un LLM puis relue) |
| `relecteur` | Personne qui a relu la question ; texte libre, non contrôlé | Vide pour les 30 questions d'origine |

Les 30 questions d'origine sont `reglage`, `main`, sans niveau ni relecteur.

Règles de validation (`validate_questions`, `src/eval/questions.py`) : le jeu est contrôlé en entier avant tout calcul, et le run s'arrête en listant chaque problème avec la question et le champ fautif. Sont refusés :

- une valeur hors liste dans `type_question`, `niveau`, `origine` ou `jeu` ;
- un couple de `attendus` mal formé, ou dont `texte_id:article` n'est pas une disposition du corpus ;
- des `attendus` en désaccord avec les colonnes `texte_id` et `article` ;
- un `refus` qui a des `attendus`, ou une autre question qui n'en a pas ;
- un doublon exact (mêmes mots, après normalisation NFC, minuscules, sans ponctuation) ;
- un quasi-doublon : ROUGE-L strictement supérieur à 0,7 entre deux questions (seuil du livre 2606.24937, p. 361 ; D-042). Entre deux jeux différents, c'est une « fuite possible », et une même question dans deux jeux est refusée : réglage et test doivent rester disjoints.

Pour un jeu qui contient des questions `test`, le run affiche l'écart à la répartition visée de D-033 (60 questions : `simple` 8, `synonyme` 10, `multi-textes` 10, `renvoi` 10, `version` 8, `piège` 6, `refus` 8).

Option `--jeu {reglage,test,lot-textes}` de `python -m src.eval.run` : ne note que les questions de ce jeu, après avoir validé le jeu entier ; elle est inscrite dans `config.yaml` (clé `jeu`, absente sans l'option). Régler sur `reglage`, jamais sur `test` (consigne de l'aide de la commande).

### Comparaison de deux runs

`python -m src.eval.compare RUN_A RUN_B [--seed N] [--n-boot N]` compare le run B au run A sur leurs `per_question.csv` (D-037, D-043). Il s'agit soit de deux runs de recherche (colonne `recall@10`), soit de deux runs de réponse (colonnes `a_refuser` et `refus`) ; un mélange arrête la commande. Pour la recherche, les deux runs doivent avoir les mêmes questions et les mêmes `attendus` ; sinon la commande s'arrête. Les questions de refus sont exclues. Pour chaque métrique (recall@5, recall@10, rang réciproque dont la moyenne est le MRR), la sortie donne :

- l'écart B − A (positif : B fait mieux) ;
- l'intervalle de confiance à 95 % de cet écart, par bootstrap apparié (10 000 tirages et graine 0 par défaut, tous deux affichés) ;
- la valeur p du test des signes exact bilatéral ;
- le nombre de questions gagnées et perdues, avec leurs identifiants (les égalités sont écartées) ;
- la conclusion : « différence démontrée » seulement si l'intervalle exclut 0 **et** p < 0,05 ; sinon « pas de différence démontrée ».

**Runs de réponse.** Les deux runs doivent avoir les mêmes questions et les mêmes `a_refuser`. La métrique est le **refus à tort** (1 si `refus` = oui), sur les seules questions à répondre. L'écart reste B − A, mais ici **une baisse est un gain** : « gagnées » désigne les questions refusées en A et répondues en B. Intervalle, test des signes et conclusion sont les mêmes que ci-dessus. Si les deux runs ont la colonne `reponse_mixte` (D-049), « refus ou réponse mixte » est comparé aussi ; sinon elle est ignorée. La sortie donne le taux de chaque run avec son intervalle de Wilson à 95 %. Un avertissement, sans arrêt, signale (D-020) : un matériel différent (famille de système, ou carte graphique `machine.gpu` de `metrics.json`, à défaut `machine.cpu_model`), une puce non renseignée, ou une empreinte absente.

Le détail des champs est dans [`../experiments/README.md`](../experiments/README.md).

## 7. Hors périmètre

Voir [`context.md`](context.md), section « Périmètre ».
