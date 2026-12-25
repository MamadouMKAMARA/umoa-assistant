# Journal des décisions

Une entrée par décision. Statuts : **acceptée** (je l'ai validée), **proposée** (à valider ou à tester), **remplacée** (une décision plus récente la remplace).

Format : contexte → décision → raisons → conséquences.

## En bref : les 10 décisions à connaître

| # | Décision | Pourquoi | Détail |
| --- | --- | --- | --- |
| 1 | **Tout tourne en local, avec des modèles ouverts** | Une banque centrale garde ses données ; le prix à payer est un petit modèle sur 8 Go de mémoire | D-004 |
| 2 | **L'évaluation avant l'architecture** : on n'ajoute une étape que si elle montre un gain | Éviter la complexité inutile | D-003, D-005 |
| 3 | **Découper les textes par article ou définition**, pas par taille fixe | L'assistant peut citer l'article exact, et le découpage peut changer sans casser les citations | D-015 |
| 4 | **Garder les textes abrogés et lire leur statut au moment de la question** | Une abrogation se corrige dans une seule ligne, sans reconstruire l'index | D-007, D-016 |
| 5 | **Vérifier chaque citation par du code, et refuser sans citation valide** | Un refus se mesure ; une réponse plausible mais fausse ne se voit pas | D-017 |
| 6 | **Refuser la recherche hybride et le reclassement, malgré un meilleur score global** | Le critère était fixé avant la mesure ; avec le reclassement, les questions sur la version des textes reculaient | D-018, D-019 |
| 7 | **Ne pas parler de gain sans deux tests statistiques concordants** | Sur 28 questions, le hasard ressemble à un progrès | D-037, D-043 |
| 8 | **Préférer un modèle plus gros à une astuce de format** | Forcer le petit modèle en JSON supprimait les refus, mais surtout en donnant des réponses fausses | D-050 |
| 9 | **Le modèle écrit la requête, jamais le chiffre** | Un chiffre faux présenté comme officiel est l'erreur la plus grave | D-056, D-060 |
| 10 | **Écarter les valeurs incohérentes de la source, sans les corriger** | Corriger serait inventer une statistique officielle | D-057, D-065 |

---

> Les décisions d'organisation interne ne sont pas reprises ici : D-009, D-013, D-020, D-022, D-023, D-025, D-027, D-041, D-042, D-044, D-045, D-051, D-053.
> D-020 posait une règle utile : deux runs ne se comparent que s'ils ont tourné sur le même matériel.

## D-001 : Projet combiné RAG + NL2SQL, plutôt que la détection de fraude

- **Statut** : acceptée (31 octobre 2026)
- **Contexte** : trois pistes envisagées : RAG sur les textes, NL2SQL sur les statistiques, détection de fraude sur PI-SPI.
- **Décision** : construire un assistant combiné RAG + NL2SQL.
- **Raisons** : données réelles et publiques ; couvre à la fois les textes et les chiffres d'une banque centrale (RAG et NL2SQL). La fraude exigerait des données synthétiques, moins crédibles.
- **Conséquences** : la détection de fraude reste une piste pour un projet ultérieur.

## D-002 : Le RAG d'abord, le NL2SQL ensuite

- **Statut** : acceptée (31 octobre 2026)
- **Décision** : V1 = RAG sur les textes ; V2 = NL2SQL ; V3 = routeur.
- **Raisons** : le RAG est la partie où j'ai le plus à apprendre ; le NL2SQL réutilise des acquis.

## D-003 : Le corpus et l'évaluation avant l'architecture

- **Statut** : acceptée (31 octobre 2026)
- **Décision** : phase 0 consacrée à la structure des textes et au jeu de test ; pas de code avant.
- **Raisons** : la structure des textes dicte le découpage ; sans jeu de test, aucun choix d'architecture n'est mesurable.

## D-006 : Premier corpus = la LBC/FT, depuis la rubrique « Réglementations »

- **Statut** : acceptée (2 novembre 2026)
- **Contexte** : le plan initial partait du chapitre I du Recueil des textes légaux et réglementaires.
- **Décision** : commencer par 5 textes LBC/FT de la rubrique [Réglementations](https://www.bceao.int/fr/reglementations) de bceao.int.
- **Raisons** : le Recueil date de 2015-2016 et est en partie dépassé ; la rubrique est à jour et classée par domaine ; la LBC/FT offre un thème cohérent, toute la hiérarchie des textes et des cas d'abrogation.
- **Conséquences** : le Recueil n'est plus une source prioritaire ; liste détaillée dans les notes de travail (non publiées).

## D-004 : Modèles open-source exécutés en local

- **Statut** : acceptée (6 novembre 2026)
- **Contexte** : machine de développement = MacBook M1, 8 Go de mémoire unifiée, disque presque plein (3,8 Go libres le 6 novembre 2026).
- **Décision** : embeddings, reranker et LLM open-source, exécutés en local. Le LLM de génération est un petit modèle (3 à 4 milliards de paramètres, quantifié, environ 2 à 3 Go) ; aucune API externe sans accord explicite.
- **Raisons** : contrainte de souveraineté crédible pour une banque centrale. Avec 8 Go de mémoire, un modèle de 7 milliards de paramètres quantifié (environ 4 à 5 Go) laisserait trop peu de place au reste du pipeline.
- **Conséquences** : libérer environ 15 Go de disque avant la phase 1. La qualité de génération en français sera limitée : la phase 1 mesure d'abord la recherche (recall@10, MRR), qui ne dépend pas du LLM. Si la génération s'avère le point faible, rouvrir la décision (modèle plus gros, machine distante) avec des chiffres.

## D-005 : Une ascension progressive, pas une échelle obligatoire

- **Statut** : acceptée (8 novembre 2026, atelier « architecture cible ») ; proposée auparavant
- **Décision** : baseline naïve → découpage par article + hybride + reranker (V1) ; GraphRAG et recherche agentique seulement si l'évaluation le justifie.
- **Raisons** : éviter la complexité inutile ; chaque étape doit montrer un gain mesuré.
- **Complément du 8 novembre 2026** :
  - **Ordre de la phase 2**, une expérience à la fois, chacune avec sa prédiction (règle 8) et son run : (1) découpage par disposition (D-015) ; (2) nettoyage des en-têtes, sommaires et numéros de page ; (3) recherche hybride dense + BM25 ; (4) reranker. Le découpage vient d'abord parce qu'il fixe les identifiants dont dépend tout le reste ; l'hybride mesuré sur les chunks actuels serait à remesurer. Le découpage retire déjà une partie du bruit : le nettoyage mesuré ensuite rapportera moins, et c'est attendu.
  - **Critère de retour en arrière** : un changement est annulé si le recall@10 global baisse de plus d'environ 0,04 (une question sur 28) sans gain sur le MRR, ou si le recall@10 d'un type de question d'au moins 3 questions baisse. Un gain global qui ferait reculer les questions `version` serait un recul pour un assistant réglementaire.

## D-007 : Les textes abrogés restent dans l'index, avec leur statut

- **Statut** : acceptée (6 novembre 2026)
- **Contexte** : LBC-05 (instruction 007-09-2017) est abrogée par LBC-03. BSARD retire les articles abrogés de son corpus.
- **Décision** : indexer les textes abrogés, avec le champ `statut` du modèle de données (`en vigueur`, `abrogé`) et `remplace_par`.
- **Raisons** : les questions de type `version` (Q021 à Q024) exigent de connaître l'ancien texte, par exemple pour dire quelle instruction la 007-09-2017 a remplacée ; un utilisateur peut citer un ancien numéro d'article.
- **Conséquences** : la génération doit répondre avec le texte en vigueur et signaler explicitement un passage abrogé ; les questions `version` mesurent si un passage abrogé est cité comme s'il était en vigueur. Filtrer ou pénaliser les abrogés à la recherche reste une expérience possible en phase 2.

## D-008 : Phase 1 limitée aux 5 textes LBC/FT

- **Statut** : acceptée (6 novembre 2026) ; corpus porté à 6 textes par D-011
- **Décision** : le Règlement n° 15/2002/CM/UEMOA et le Recueil des textes sur les SFD sont déplacés dans `corpus/raw/hors-perimetre/` ; ils ne sont ni inventoriés ni indexés.
- **Raisons** : aucune question du jeu de test ne porte sur eux ; les indexer ajouterait du bruit sans pouvoir le mesurer.
- **Conséquences** : on les réintègre quand le corpus s'étend au-delà de la LBC/FT, avec des questions associées.

## D-010 : Un dossier par run d'expérience, pas de journal d'avancement séparé

- **Statut** : acceptée (6 novembre 2026)
- **Contexte** : la règle 2 exige un score avant/après à chaque changement de la recherche. Rien ne prévoyait où garder la configuration et les résultats de chaque run.
- **Décision** : chaque exécution de l'évaluation écrit un dossier `experiments/AAAA-MM-JJ-<sujet>/` avec `config.yaml`, `metrics.json` et `notes.md` (versionnés) et `per_question.csv` (trace, non versionnée).
- **Raisons** : un score sans sa configuration ne se reproduit ni ne se défend ; les petits fichiers versionnés sont des preuves lisibles sur GitHub ; un sixième endroit pour l'avancement finirait par contredire les autres.
- **Alternatives écartées** : MLflow (suivi d'expériences avec interface, local, mais surdimensionné pour une dizaine de runs sur 30 à 100 questions) ; une ligne par run dans `decisions.md` (mélange mesures et décisions) ; un journal d'avancement (redondant).
- **Conséquences** : le script d'évaluation de la phase 1 écrit lui-même le dossier de run. Si les runs deviennent nombreux (balayage de paramètres en phase 2), réévaluer MLflow.


## D-011 : La Décision n° 003/2024 entre dans le corpus (LBC-06)

- **Statut** : acceptée (6 novembre 2026)
- **Contexte** : la Loi uniforme renvoie plusieurs seuils à « l'autorité compétente » sans que LBC-02 les fixe (art. 17 h, 54, 74 notamment). LBC-04 cite dans ses visas la Décision n° 003 du 28/03/2024/CM/UMOA, qui « complète » LBC-02.
- **Décision** : ajouter cette décision au corpus de la phase 1 sous l'identifiant LBC-06, en vigueur. Le corpus passe de 5 à 6 textes.
- **Raisons** : sans elle, le système ne peut pas répondre aux questions sur ces seuils, ou doit refuser à tort ; c'est le maillon « décision » de la hiérarchie loi → décision → instruction. Elle confirme la leçon AUEB/BSARD : le corpus doit contenir les textes d'application.
- **Conséquences** : Q010 n'est plus une question de refus mais une question multi-textes (LBC-01 art. 74 + LBC-06 art. 4) ; le jeu de test n'a plus que 2 questions de refus. LBC-06 est un scan sans couche de texte : l'OCR (reconnaissance optique des caractères) est nécessaire dès la phase 1. Seuils de la Loi uniforme encore sans source dans le corpus : art. 70, 71 et 73.

## D-012 : Paramètres de la baseline naïve (phase 1)

- **Statut** : acceptée (6 novembre 2026)
- **Contexte** : la phase 1 doit fournir un score de référence. Deux PDF n'ont pas de texte exploitable sans OCR : LBC-02 et LBC-06 sont des scans sans couche de texte, et ils sont attendus dans 8 des 28 questions avec article (Q001 à Q005, Q008, Q010, Q026), dont 5 entièrement (Q001 à Q005). La machine a 8 Go de RAM et environ 10 Go de disque libre ; aucun modèle n'est installé dans Ollama.
- **Décision** :
  1. **Périmètre** : pipeline de bout en bout (extraction → découpage → index → recherche → réponse du LLM), mais seule la recherche est évaluée (recall@k, MRR). La génération tourne pour vérifier que la chaîne fonctionne ; elle n'est pas notée en phase 1.
  2. **Extraction** : PyMuPDF page par page ; une page qui rend moins de 50 caractères passe à l'OCR Tesseract en français. L'OCR est la même pour toutes les versions du pipeline : c'est une entrée, pas une amélioration.
  3. **Embeddings** : `bge-m3` via Ollama (multilingue, environ 1,2 Go, contexte de 8 192 tokens, donc aucun chunk tronqué).
  4. **Découpage** : taille fixe de 1 000 caractères, chevauchement de 200, sans tenir compte de la structure (titres, articles, sauts de page).
  5. **Index** : matrice NumPy en mémoire, similarité cosinus exhaustive ; aucune base vectorielle (quelques centaines de chunks).
  6. **LLM** : `qwen2.5:3b` via Ollama (environ 1,9 Go, bon en français), avec les 5 premiers chunks en contexte.
  7. **Métrique principale : recall@10**, rapportée avec recall@5 et MRR, au global et par type de question. Le recall d'une question est la part de ses couples (texte, article) attendus retrouvés dans les k premiers chunks ; on fait la moyenne sur les questions. Les 2 questions de refus (Q025, Q030) sont exclues du recall.
  8. **Correspondance chunk → article** : à l'extraction, un repérage des en-têtes « Article N » en début de ligne donne à chaque chunk la liste des articles qu'il recouvre (`texte_id`, articles, pages, statut). Ces métadonnées servent seulement à l'évaluation, jamais à la recherche. L'évaluation se fait au niveau de l'article : « Article 2 (définition 12) » compte comme « Article 2 ».
- **Raisons** :
  - Sans OCR, la baseline mesurerait des textes absents, pas la qualité de la recherche.
  - `bge-m3` est le modèle multilingue de référence qui tient en mémoire. Il servira aussi en phase 2 : changer de modèle en même temps que le découpage mélangerait deux effets.
  - Avec 1 000 caractères, un chunk couvre 1 à 2 articles de taille médiane (environ 700 caractères), ce qui est un réglage par défaut courant.
  - D-004 annonçait déjà recall@10 : le jeu de test contient des questions multi-textes, et 5 places sont trop justes pour 2 ou 3 articles attendus découpés en plusieurs chunks.
  - L'article est le niveau que citera l'assistant ; un niveau plus fin (définition) demande le parser de la phase 2.
- **Conséquences** :
  - Installé le 6 novembre 2026 : `tesseract` 5.5.4 (Homebrew), avec le modèle français `fra.traineddata` de `tessdata_best` copié dans `/opt/homebrew/share/tessdata` plutôt que tout `tesseract-lang` (environ 650 Mo) ; `ollama` et `pytest` dans `.venv` (`pymupdf` et `numpy` y étaient déjà) ; les modèles `bge-m3` et `qwen2.5:3b` (environ 3 Go). L'OCR de LBC-06 page 1 rend environ 3 000 caractères au lieu de 0.
  - Le nombre d'articles repérés par texte est vérifiable avec l'inventaire (207, 10, 22, 31, 16, 5) et devient un test.
  - L'évaluation au niveau de l'article est indulgente pour les définitions de l'art. 2 : c'est une limite connue de la baseline.
  - Tous ces réglages seront revus à l'atelier « architecture cible ».

## D-014 : Règles d'évaluation et découpage en tickets du reste de la phase 1

- **Statut** : acceptée (7 novembre 2026), à l'issue de une séance de cadrage sur le reste de la phase 1.
- **Contexte** : D-012 fixe les paramètres de la baseline, mais pas plusieurs règles dont dépend le score : le format des articles attendus, quand un chunk « contient » un article, la définition du MRR pour plusieurs articles, le nettoyage du texte et l'ordre des tickets. Q027 attend 3 articles sur 2 textes, et les colonnes `texte_id` et `article` de `eval/questions.csv`, lues par position, ne disent pas lequel va avec lequel.
- **Décision** :
  1. **Articles attendus** : `eval/questions.csv` reçoit une colonne `attendus` faite de couples explicites `texte_id:article` séparés par « ; » (Q027 : `LBC-01:2 ; LBC-01:29 ; LBC-03:5`). Le score se calcule sur cette colonne ; les colonnes `texte_id` et `article` restent pour la lecture humaine, et un test vérifie que les trois concordent.
  2. **Chunk qui contient un article** : un chunk compte pour un article dès qu'il en partage un caractère, même s'il ne contient que l'en-tête. C'est une indulgence connue, comme celle des définitions de l'art. 2 ; le run E compte les cas concernés.
  3. **MRR** : 1/rang du premier chunk qui recouvre l'un des articles attendus de la question (0 si aucun dans le top-k) ; moyenne sur les questions, sans les questions de refus.
  4. **Aucun nettoyage en phase 1** : le sommaire, les en-têtes répétés et les numéros de page vont dans l'index en l'état. Le nettoyage sera une expérience de phase 2, avec un score avant/après (règle 2).
  5. **Parties d'un texte** : chaque texte se divise en `préambule` (tout ce qui précède l'article premier : titre, visas, sommaire), `dispositif` (les articles) et `annexe` (de la première ligne commençant par « ANNEXE » en majuscules jusqu'à la fin). L'intervalle d'un article s'arrête au prochain en-tête d'article ou au début des annexes. Chaque chunk porte une liste `parties` ; les chunks du préambule et des annexes ont `articles = []`. Comme `articles`, ce champ sert au diagnostic, jamais à la recherche. Les formules de signature (« Fait à Dakar… ») restent dans le dernier article.
  6. **Métadonnées d'un chunk de taille fixe** : `articles`, `pages` et `parties` sont des listes (un chunk de 1 000 caractères peut couvrir plusieurs articles et plusieurs pages) ; `assujettis` est recopié de l'inventaire ; `chemin` et `renvois` sont présents mais vides en phase 1. La spécification passe au pluriel ; une liste à un élément couvre aussi l'architecture cible (un chunk = un article).
  7. **Statut visible du LLM** : dans le prompt de génération, chaque chunk est précédé d'un en-tête `[texte_id, art. N, statut, remplacé par …]`, avec la consigne de signaler qu'un texte est abrogé quand on le cite.
  8. **Run rejouable** : `config.yaml` enregistre, en plus des paramètres, de `git_commit` et de `questions_sha`, l'empreinte de chaque `pages.jsonl`, l'empreinte (digest) des modèles Ollama utilisés et la version de Tesseract.
  11. **Trace du run** : `per_question.csv` reste plat (`id`, `type_question`, `difficulte`, `attendus`, `trouves@10`, `recall@5`, `recall@10`, `first_hit_rank`) ; `traces.jsonl` (non versionné) donne pour chaque question ses 10 chunks avec `chunk_id`, `score`, `texte_id`, `articles`, `parties` et le nombre de caractères partagés avec chaque article attendu.
  12. **Ventilation** : `metrics.json` donne les scores au global, par type et par difficulté, toujours avec `n` ; `notes.md` ne tire aucune conclusion d'un groupe de moins de 3 questions.
- **Raisons** :
  - Les annexes font partie intégrante des instructions (elles le disent) : ce n'est pas du bruit, mais les compter dans le dernier article fausserait le recall. Le champ `parties` coûte un passage déjà fait et permet au run E de dire combien de places du top-10 vont au sommaire ou aux annexes.
  - Sans statut dans le prompt, le LLM peut présenter une règle abrogée (LBC-05) comme en vigueur, contre la règle 1.
  - PDF, `pages.jsonl` et index ne sont pas versionnés (règle 4) : sans leurs empreintes, un changement d'OCR ou de modèle changerait le score sans laisser de trace.
  - Les métriques définissent le score : elles passent avant l'index, et une recherche factice donne un run complet sans dépendre d'Ollama. Si la tranche 3 casse, c'est l'index, pas l'évaluation.
  - La trace en JSON chiffre les deux indulgences (chunk réduit à l'en-tête, places prises par le préambule ou les annexes) ; avec 1 ou 2 questions par groupe (renvoi, piège), une moyenne ne veut rien dire.
  - Une colonne explicite se relit d'un coup d'œil ; une exception dans le code de normalisation cacherait une donnée du jeu de test.
  - La règle « un caractère suffit » est la plus simple à tester, et le parsing, le découpage et la recherche seront tous revus en phase 2 : on note l'indulgence plutôt que de fixer un seuil arbitraire.
  - Le MRR mesure à quel rang arrive le premier résultat utile ; le recall@10 mesure déjà si tous les articles sont là.
  - Nettoyer dans la baseline mélangerait deux effets et l'on ne saurait jamais ce que le nettoyage rapporte.
  - A2 et A3 sont des fonctions pures aux contrats nets ; B, C et E ne valent rien séparément, et un ticket de bout en bout y révèle tôt les problèmes d'intégration (Ollama, format des runs). La génération n'est pas notée en phase 1.
- **Conséquences** :
  - Le motif de repérage des articles doit accepter « Article2 » sans espace : l'OCR de LBC-02 et LBC-06 colle le numéro (5 articles sur 10 et 4 sur 5 retrouvés avec un motif strict).
  - La ligne « à nettoyer avant le découpage » des notes de travail locales (non publiées) renvoie désormais à la phase 2.
  - Le modèle de données de `docs/specification.md` passe à `articles`, `pages` et `parties` ; l'exemple de `config.yaml` dans `experiments/README.md` est mis à jour (6 textes, 1 000/200, empreintes).
  - Seule fausse alerte connue pour « ANNEXE » : le sommaire de LBC-01 (p. 4), déjà dans le préambule.

## D-015 : La disposition comme unité citable, et des identifiants structurels

- **Statut** : acceptée (8 novembre 2026), atelier « architecture cible » (notes de travail locales, une séance de cadrage).
- **Contexte** : en phase 1, `chunk_id = LBC-03-0001` est un numéro d'ordre. Dès que le découpage change (phase 2), tous les identifiants changent : les traces de deux runs ne se comparent plus chunk par chunk, une citation enregistrée ne pointe plus vers le même texte, un retour utilisateur devient illisible. L'art. 2 de LBC-01 (64 définitions, environ 29 000 caractères) est 40 fois plus long que l'article médian : cité en bloc, il ne dit pas quelle définition appuie la réponse (Q027).
- **Décision** :
  1. **Disposition** : le plus petit élément de texte que l'assistant cite. C'est un article, ou une définition d'un article de définitions (LBC-01 art. 2, LBC-03 art. 2, LBC-04 art. 2, LBC-05 art. premier). Les alinéas et les points a), b), c) ne sont pas des dispositions.
  2. **Identifiant de disposition** (`unit_id`) : `texte_id:art-N` (« article premier » → `art-1`) ; `texte_id:art-N:def-M`, où M est le numéro donné par le texte, ou l'ordre d'apparition quand le texte n'en donne pas (LBC-05, définitions à tirets : numéro attribué par nous, noté comme tel). Le terme défini est gardé dans un champ `terme`, hors de l'identifiant.
  3. **Annexes et préambule** : une annexe est une disposition citable (`texte_id:annexe-K`). Le préambule (titre, visas, sommaire) a un identifiant (`texte_id:preambule`) pour être retrouvé et tracé, mais il est marqué non citable.
  4. **Chunk** : `chunk_id = unit_id#n`, avec un suffixe toujours présent (`LBC-01:art-5#1`, même pour un seul chunk). Le seuil au-delà duquel une disposition est découpée en plusieurs chunks est un paramètre réglé par l'évaluation. Chaque chunk porte `content_sha`, l'empreinte de son texte, pour repérer un texte modifié sous le même identifiant.
  5. **Évaluation** : toujours au niveau de l'article (D-012) ; `LBC-01:art-2:def-12` compte pour `LBC-01:2`.
  6. **Entrée d'un texte dans l'index** : un texte n'est indexé qu'après le contrôle de sa structuration (nombre d'articles repérés égal à `nb_articles` de l'inventaire, définitions repérées). Sinon, il reste à part, avec un rapport.
- **Raisons** :
  - Citations, évaluation et retours utilisateur pointent vers la disposition, jamais vers le découpage : on peut changer le découpage sans casser le reste.
  - Les définitions sont la seule sous-unité que la structure rend fiable (numéros « 1. », « 2. » ou tirets) ; les alinéas dépendent d'un OCR qui perd déjà les puces des listes (LBC-04).
  - Le numéro est celui du texte lui-même, stable tant que le texte ne change pas ; un identifiant tiré du terme dépendrait de l'OCR (« oe»sonne » pour « personne » dans LBC-04) et de l'orthographe.
  - Un suffixe uniforme évite un cas particulier dans l'analyse, et un chunk ne change pas de nom quand on change le seuil de découpage.
  - Un PDF mal extrait (scan, « Article2 » collé) ne doit pas entrer dans l'index en silence et faire baisser le score.
- **Alternatives écartées** : numéro d'ordre (actuel) ; empreinte du contenu comme identifiant (illisible, change au moindre caractère corrigé par le nettoyage) ; UUID (aucune stabilité entre deux constructions) ; grain de l'alinéa ; identifiant tiré du terme défini ; « unité citable » ou « passage » comme nom (« disposition » est le mot du domaine).
- **Complément (8 novembre 2026, ticket 03 de la phase 2)** : l'index par disposition est un index à part (`indexes/bge-m3-dispositions/`, `--chunking dispositions`) ; l'index de la baseline reste le défaut, intact, pour que `baseline-naive` reste relançable et que le run 05 compare deux index. Un texte sauté au contrôle (point 6) est consigné dans `meta.json` (`skipped`). Les intitulés écrits sur plusieurs lignes sont recollés (règle et limites dans les notes de structure, non publiées), choix de l'utilisateur après l'audit.
- **Complément (9 novembre 2026, ticket 04 de la phase 2)** : (A) le numéro attribué par nous est un booléen `numero_attribue` sur la disposition seulement, le chunk garde ses champs ; (B) une définition reprend l'intitulé de son article (« Définitions »), son terme va dans `terme` ; (C) un article de définitions est repéré par un intitulé exactement égal à « Définitions » (un intitulé prolongé n'est pas découpé, limite notée dans `src/ingest/dispositions.py`). Le contrôle de structure échoue si les numéros de définitions ont un trou ou si l'article n'en contient aucune ; un manque après la dernière définition reste indétectable.
- **Conséquences** : le premier ticket de la phase 2 est le découpage par disposition, avec un parser qui repère définitions et annexes. Le terme « disposition » entre dans `docs/glossaire.md` ; « passage » sort de la spécification. Faire des visas des dispositions citables reste possible si des questions le demandent.

## D-016 : Le registre des textes, lu au moment de la requête

- **Statut** : acceptée (8 novembre 2026), atelier « architecture cible ».
- **Contexte** : en phase 1, le statut d'un texte est recopié dans chaque chunk au découpage, donc figé dans l'index, et rien ne contrôle l'inventaire (limite notée lors de la revue de conception de la phase 1). Si la BCEAO abroge LBC-04 demain, il faut reconstruire l'index ; sinon, l'assistant le présente comme en vigueur.
- **Décision** : `corpus/inventaire.csv` est le **registre des textes**, la seule source du statut, de `remplace_par` et des dates. Le chunk ne porte plus le statut : il est lu dans le registre, par `texte_id`, au moment de la requête. L'empreinte de l'inventaire va dans chaque trace (D-017). Un test de cohérence s'exécute au démarrage : identifiants connus, `remplace_par` qui pointe vers un texte du registre, statut parmi les valeurs admises.
- **Raisons** : une seule source de vérité ; une abrogation ne demande aucune reconstruction ; la lecture coûte une jointure sur quelques lignes.
- **Alternatives écartées** : recopie avec contrôle de fraîcheur de l'index (deux sources qui peuvent encore diverger) ; table séparée construite et versionnée avec l'index (même défaut, une étape de plus) ; statut par article (aucun cas de modification partielle dans le corpus actuel).
- **Conséquences** : en phase 2, le découpage cesse d'écrire `statut` dans les chunks, et l'en-tête du prompt (D-014, point 7) lit le registre. Un statut par article pourra s'ajouter plus tard par une colonne de l'inventaire (`modifie_par`), sans changer le contrat des chunks.
- **Complément (8 novembre 2026, ticket 01 de la phase 2)** : un quatrième contrôle refuse un `remplace_par` égal à l'`id` de la même ligne (un texte ne se remplace pas lui-même). Raison : une faute de copie donnerait l'en-tête « abrogé, remplacé par LBC-05 » sur LBC-05, et le LLM ne saurait plus vers quel texte renvoyer. Proposé par l'audit, accepté par l'utilisateur. Les cycles (A remplacé par B, B par A) ne sont pas contrôlés. Un `remplace_par` rempli sur un texte en vigueur reste admis.

## D-017 : Les contrats du pipeline : candidats, refus, vérification, enveloppe et trace

- **Statut** : acceptée (8 novembre 2026), atelier « architecture cible ».
- **Contexte** : en phase 1, `search()` rend une liste finale et `answer()` du texte libre. On ne sait pas quelle étape perd le bon article, on ne peut ni vérifier les citations ni mesurer la fidélité, et rien ne permettra au routeur (V3) de combiner une réponse sur les textes et une réponse chiffrée.
- **Décision** :
  1. **Candidats** : chaque étape de recherche (dense, BM25, fusion, reranker) prend et rend une liste de candidats `{chunk_id, unit_id, texte_id, articles, scores: {dense, bm25, fused, rerank}, ranks: {…}}`, qui garde les scores et les rangs de toutes les étapes passées. Le pipeline est une liste d'étapes décrite dans `config.yaml` (`retrievers`, `fusion`, `reranker`).
  2. **Refus** : un bloc à part, entre la recherche et la génération, qui refuse si le meilleur score passe sous un seuil ; le LLM garde le droit de s'abstenir. Chaque refus porte son motif (`seuil`, `abstention du LLM`, `citations invalides`). Le seuil est réglé par l'évaluation ; il faudra plus que les 2 questions de refus actuelles (phase 3).
  3. **Vérification des citations**, dans le pipeline : une citation est valide si la disposition citée faisait partie des chunks donnés au LLM et si elle est citable (pas le préambule). Si aucune affirmation ne garde de citation valide, la réponse devient un refus (motif `citations invalides`) ; sinon, elle est gardée avec un avertissement pour les citations invalides. Citer une disposition abrogée reste valide, mais la réponse affiche son statut. Le contrôle « le passage appuie l'affirmation » (fidélité) relève de l'évaluation (`rag-eval`), pas du pipeline, tant qu'un score ne montre pas qu'il en vaut le coût sur le M1.
  4. **Enveloppe de réponse**, tronc commun à V1, V2 et V3 : `trace_id`, `module` (`textes`, `chiffres`, `mixte`), `refus` (`oui`, `motif`), `texte`, `affirmations` (`texte`, `citations` : liste de `unit_id`), `sources`, `verification`. Pour V1, une source est `{unit_id, texte_id, article, statut, remplace_par, extrait}` ; le détail des sources V2 est fixé en phase 4. Le choix entre marqueurs `[1]` et sortie JSON pour remplir les affirmations reste à l'évaluation.
  5. **Trace** : une ligne JSON par appel, la même pour l'évaluation et pour la démo, avec `schema_version`. Elle contient la question, les versions (`git_commit`, empreintes de l'index, de l'inventaire, des modèles, du prompt et de la configuration), pour chaque étape ses candidats (tous ceux qu'elle transmet à la suivante), ses scores et sa durée en ms, le prompt complet, la sortie brute du LLM, la décision de refus, la vérification, l'enveloppe et un champ `retour`. `traces.jsonl` (D-014, point 11) en devient un sous-ensemble, étendu sans être cassé.
  6. **Latence** : aucune cible fixée. La P95 (la durée sous laquelle tombent 95 % des requêtes) est notée dans chaque `metrics.json` à partir de la phase 2 ; la cible sera fixée en phase 6 à partir de ces mesures.
  7. **Boucle utilisateur** (conçue maintenant, construite en phase 6) : un retour `{trace_id, pouce: +1/-1, commentaire}` ; une revue hebdomadaire transforme une question réelle mal traitée en ligne candidate de `eval/questions.csv`, avec des articles attendus vérifiés à la main dans le texte (règle 1), jamais repris de la réponse de l'assistant.
- **Raisons** :
  - Les scores de chaque étape permettent de dire quelle étape perd l'article attendu (`rag-diagnose`) ; changer de composant revient à changer une ligne de configuration, déjà consignée par le dossier de run (D-010).
  - Un refus décidé seulement dans le prompt ne se règle ni ne se mesure : sur Q001, `qwen2.5:3b` a déjà assemblé trois articles en une réponse plausible et fausse.
  - Les deux contrôles de citation retenus sont déterministes et gratuits ; la fidélité demande un juge, coûteux sur 8 Go de mémoire.
  - Le tronc commun est ce dont le routeur aura besoin ; le détail des sources V2 dépend de données pas encore vues.
  - Les traces ne sont pas versionnées (D-010) et restent petites (30 questions) : les garder complètes ne coûte rien et sert les deux boucles.
  - Une cible de latence sans mesure serait une supposition.
- **Alternatives écartées** : chaque étape rend seulement sa liste classée ; refus confié au seul LLM, ou au seul seuil ; vérification par juge LLM dans le pipeline ; enveloppe complète V2 dès maintenant, ou enveloppe V1 seulement ; traces minimales (empreintes et top-k final) ; cible de latence de 15 s.
- **Conséquences** : la phase 2 réécrit `search()` et `answer()` selon ces contrats ; `metrics.json` gagne la P95 et la ventilation par étape ; la boucle de développement gagne une colonne « première étape qui perd l'article attendu ».
- **Complément (19 novembre 2026, ticket 09 de la phase 2)** : un quatrième motif de refus, `réponse vide`, quand la sortie du LLM ne contient aucune phrase (vide, ou seulement des marqueurs comme « [1] »). Une réponse gardée signale aussi chaque affirmation restée sans citation valide (avertissement et champ `verification.affirmations_sans_citation`). Raison : l'essai réel de la CLI avec `qwen2.5:3b` a donné « [1] » seul sur 2 questions sur 4, affiché comme « citations invalides » alors qu'aucune citation n'était fausse ; sur Q002, la phrase qui portait la réponse (LBC-02, art. 8) n'avait aucun marqueur et passait sans signal. Le motif doit dire ce qui a échoué pour que les refus se comptent par cause. Points de test validés par l'utilisateur. Le prompt ne change pas : améliorer le format de sortie du LLM est une expérience à mesurer à part. *Mise à jour (ticket 08, D-046)* : « [1] » seul est désormais `oubli de citer` ; `réponse vide` ne reste que pour une sortie vide.
- **Complément (18 décembre 2026, ticket 10 de la phase 2)** : le refus par seuil porte le motif `aucune disposition pertinente` (récit 51), et non `seuil` comme écrit au point 2 : le motif dit ce que voit l'utilisateur, la cause reste dans `verification.seuil` (`{meilleur_score, seuil}`). Le score comparé est celui de la dernière étape du pipeline (reranker, sinon fusion, sinon recherche seule) ; un score strictement sous le seuil, ou l'absence de passage, refuse sans appeler le LLM. Règle de calibrage : plus petit meilleur score des questions qui ont une réponse, moins 0,01, arrondi vers le bas au centième ; le seuil est **provisoire** (2 questions de refus, Q025 et Q030, seules informatives puisque le seuil est calibré sur les 28 autres) et sera revu en phase 3 sur un jeu de réglage séparé. Il dépend de l'échelle du score : à recalibrer si l'index, le modèle d'embedding ou le pipeline change. Part de citations valides : marqueurs `[n]` valides sur tous les marqueurs émis par le LLM, refus compris. Points de test validés par l'utilisateur.

## D-018 : Recherche hybride refusée ; le reranker reclassera le top N de la recherche dense

- **Statut** : acceptée (10 novembre 2026), à l'issue du run `hybride` (ticket 07 de la phase 2).
- **Contexte** : le run `hybride` (BM25 maison, fusion RRF à poids égaux, k = 60, 50 candidats par recherche) fait passer le recall@10 de 0,807 à 0,839, mais le MRR de 0,684 à 0,677. Le type multi-textes (5 questions) recule de 0,717 à 0,700, parce que la fusion perd Q026 et Q027. BM25 seul a le meilleur recall@10 (0,869) et le plus faible MRR (0,606). L'union des deux top 10 contient 0,914 des articles attendus, la fusion n'en garde que 0,839. Le top 50 dense en contient 0,976, autant que l'union des deux top 50 (`experiments/hybride/notes.md`). Le ticket 08 prévoyait de reclasser « les N premiers candidats de la fusion ».
- **Décision** :
  1. Le critère de retour en arrière de D-005 s'applique tel qu'il est écrit : la configuration hybride est **refusée**, et la référence reste le run `nettoyage`.
  2. Le code reste dans le dépôt, désactivé par défaut (BM25, RRF, métriques par étape, option `--hybrid` du run), pour les diagnostics et pour une reprise éventuelle.
  3. Le reranker du ticket 08 reclasse les N premiers candidats de la **recherche dense**, et non ceux de la fusion.
  4. Aucune variante de fusion (poids, k, profondeur) n'est réglée sur les 28 questions du jeu de test. Une fusion pondérée ne sera reprise qu'avec un jeu de questions plus large, ou si le reranker échoue sur les références exactes (Q005).
- **Raisons** :
  - Un critère fixé avant la mesure ne vaut que s'il est appliqué même quand le gain global est tentant.
  - Le réservoir de 50 candidats denses plafonne déjà à 0,976 de recall : BM25 n'ajoute rien au réservoir que verra le reranker, et la fusion à poids égaux dégrade le classement.
  - Régler la fusion sur 28 questions reviendrait à ajuster le système au jeu de test (surapprentissage).
- **Alternatives écartées** :
  - accepter l'hybride malgré la baisse d'un type (gain global de +0,032 et Q005 résolue) ;
  - remplacer la recherche dense par BM25 seul (meilleur recall@10, mais le plus faible MRR) ;
  - essayer tout de suite une fusion pondérée ou un autre k.
- **Conséquences** :
  - Le ticket 08 prend pour entrée le top N dense ; sa prédiction et son run se comparent à `nettoyage`.
  - La perte de Q005 (référence exacte) reste à surveiller : si le reranker ne la récupère pas, BM25 revient comme piste.

## D-019 : Reranker refusé selon D-005 ; les dispositions non citables d'abord

- **Statut** : acceptée (13 novembre 2026), à l'issue du run `reranker` (ticket 08 de la phase 2).
- **Contexte** : le cross-encodeur `bge-reranker-v2-m3`, qui reclasse les 50 premiers candidats denses (D-018), fait passer le MRR de 0,684 à 0,748 et le recall@10 de 0,807 à 0,824 ; multi-textes passe de 0,70 à 0,90 en MRR et Q005 est retrouvée sans BM25. Mais le type `version` (5 questions) recule de 0,900 à 0,700 en recall@10 : Q023 perd LBC-05 art. 15, et Q020 (multi-textes) perd LBC-01 art. 122, tous deux au rang 2 en dense. Diagnostic : pour Q023, 5 préambules sont classés au-dessus de l'article, qui reviendrait au rang 10 sans les dispositions non citables ; pour Q020, aucun non citable n'est en cause (`experiments/reranker/notes.md`). Coût : 18,8 s par question, mémoire saturée.
- **Décision** :
  1. Le critère de D-005 s'applique tel qu'il est écrit : la configuration `reranker` est **refusée** ; la référence reste `nettoyage`.
  2. Le code reste dans le dépôt, désactivé par défaut (option `--rerank`), comme BM25 et la fusion (D-018).
  3. Le critère de D-005 n'est pas modifié après avoir vu ce résultat.
  4. Prochain changement de recherche : retirer de la recherche les dispositions non citables (préambules), piste relevée aux runs 05, 06 et 08. Le reranker sera rejugé ensuite, avec une nouvelle prédiction et le même critère.
- **Raisons** :
  - Un critère fixé avant la mesure ne vaut que s'il est appliqué même quand le gain est tentant ; D-005 nomme le type `version`, car se tromper de version est l'erreur la plus grave d'un assistant réglementaire. Accepter ici après avoir refusé l'hybride (D-018) pour un recul comparable viderait le protocole.
  - Le diagnostic montre qu'une des deux pertes vient d'un défaut en amont (les préambules), pas du reranker lui-même : corriger l'amont d'abord donne une mesure plus propre du reranker.
- **Alternatives écartées** :
  - accepter malgré le critère (le recul tient à une seule question) ;
  - assouplir le critère tout de suite pour ce run (ajustement après coup) ;
  - régler N, la troncature ou le modèle sur les 28 questions.
- **Conséquences** :
  - Le chantier « exclure les dispositions non citables de la recherche » est à cadrer (workflow D-013), puis mesuré seul, puis avec le reranker.
  - Q020 reste un échec propre au reranker, à surveiller au prochain run avec reranker.
  - Le run avec reranker doit charger moins de mémoire (Ollama et le reranker ensemble saturent 8 Go) pour mesurer une durée fiable.
  - Un critère moins grossier que « un type baisse » (28 questions, une question pèse 0,2 sur un type de 5) pourra être discuté, mais seulement pour les runs futurs et avant leur mesure.

## D-021 : Licence MIT pour le code publié, avec une note sur PyMuPDF (AGPL)

- **Statut** : suspendue le 25 décembre 2026, choix de l'auteur : `LICENSE` est retiré, une licence sera choisie plus tard. Acceptée le 18 décembre 2026. La note sur PyMuPDF reste valable.
- **Contexte** : le code part dans un dépôt public. Il dépend de PyMuPDF (`requirements.txt`), distribué sous licence AGPL-3.0 ou sous licence commerciale. L'AGPL impose à qui distribue un programme qui l'intègre, ou l'offre comme service en réseau, d'en publier le code sous la même licence.
- **Décision** : le code du dépôt est sous licence MIT (`LICENSE`, titulaire Mamadou Kamara, 2026). Le README public contient une note : PyMuPDF n'est pas inclus dans le dépôt, il est installé par `pip` et reste sous AGPL-3.0 ; qui redistribue le projet avec PyMuPDF, ou le met en ligne comme service, doit respecter les conditions de PyMuPDF (ou remplacer cette dépendance).
- **Raisons** : MIT est la licence la plus simple à lire et à réutiliser pour un dépôt de démonstration ; le dépôt ne contient aucune ligne de PyMuPDF, seulement un appel à la bibliothèque. La note rend la tension visible au lieu de la cacher.
- **Alternatives écartées** :
  - AGPL-3.0 pour tout le projet : cohérente avec PyMuPDF, mais plus restrictive pour qui voudrait reprendre une partie du code ;
  - remplacer PyMuPDF (par exemple pypdf ou pdfplumber) : lève la tension, mais change l'extraction et donc les scores (règle 2 : run avant/après), trop tard pour cette publication.
- **Conséquences** :
  - Le README vitrine (anglais) porte une section « License » avec cette note.
  - Une démo en ligne (phase 6) devra respecter l'AGPL pour PyMuPDF ou en changer : à revoir à ce moment-là.
  - Ce choix n'est pas un avis juridique ; à faire relire si le projet est un jour redistribué ou commercialisé.

## D-024 : Jeu étendu à 90 questions : 30 de réglage, 60 de test figé ; le benchmark public en vue

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Contexte** : 28 questions notées ; une question pèse environ 0,036 de recall@10, plus que la plupart des gains cherchés. Le seuil de refus (0,50) a été réglé sur ces mêmes questions (réserve 2 de D-022).
- **Décision** : 90 questions. Les 30 actuelles deviennent le **jeu de réglage** (seuils, comparaison de variantes) ; 60 nouvelles forment le **jeu de test figé**, écrites en deux lots, sans lancer le pipeline sur aucune avant que le lot soit figé. Le **benchmark public** (roadmap, idée du 13 novembre 2026) n'est pas abandonné : moment et conditions à fixer (suite de l'interrogatoire).
- **Raisons** : les 30 questions actuelles sont « usées » par le réglage ; un jeu de test neuf évite un score gonflé ; 60 questions notées ramènent le poids d'une question à environ 0,017.
- **Alternatives écartées** : 60 questions (30 + 30), jeu de test trop petit ; 100 questions ou plus tout de suite, qui exigent un second relecteur avant d'avoir l'outillage.
- **Conséquences** : le format et la méthode du jeu doivent être compatibles avec une publication (voir la décision sur le moment du benchmark). Précisé par D-036 : les 60 questions de test servent aussi au diagnostic de la phase 3.

## D-026 : Une colonne `niveau` (1 à 4) à côté du type de question

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Contexte** : `type_question` dit ce qui rend la question difficile pour la recherche ; il ne dit pas quel raisonnement il faut pour répondre.
- **Décision** : ajouter à `eval/questions.csv` une colonne `niveau` selon les 4 niveaux de Zhao et al. 2024 (arXiv 2409.14924, repris dans un cours universitaire sur le RAG) : 1 fait explicite, 2 fait implicite, 3 raisonnement explicable, 4 raisonnement caché.
- **Raisons** : deux axes indépendants (Q002 est `simple` mais de niveau 3 : comparer un montant à un seuil) ; classement des échecs plus fin ; benchmark plus lisible.
- **Alternatives écartées** : garder les 7 types seuls ; remplacer les types par les niveaux (perd l'information sur la recherche).
- **Conséquences** : les 30 questions actuelles reçoivent un niveau ; le guide d'annotation (D-025) définit chaque niveau avec un exemple du corpus.

## D-028 : Seuil qui ouvre le travail de parsing

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur, précise D-023.
- **Décision** : le travail de parsing s'ouvre si au moins **15 % des échecs classés** viennent du parsing (article mal découpé, texte illisible, montant de tableau perdu), et porte seulement sur les pages en cause. Le VLM n'est essayé que si l'OCR de repli ne corrige pas ces pages.
- **Raisons** : règle fixée avant la mesure (comme D-005) ; pas de refonte a priori.

## D-029 : La vitesse : mesurer par étape avant de fixer un objectif

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur, précise D-023.
- **Décision** : mesurer la latence par étape (recherche, reranking, génération) sur le Mac, pour les 90 questions, en p50 et p95 ; fixer ensuite un objectif écrit, et n'optimiser que l'étape qui domine.
- **Raisons** : un objectif sans point de départ est arbitraire. Prédiction de l'agent : la génération pèse plus de 80 % du temps.

## D-030 : Juge LLM sur une machine à GPU, validé par 20 relectures humaines

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Décision** : le juge tourne sur une machine à GPU (D-020) avec un modèle plus gros que le LLM de réponse ; l'utilisateur relit 20 réponses à la main ; le juge n'est utilisé que s'il est d'accord avec lui sur au moins 80 % de ces 20 réponses. Modèle précis choisi à la spec.
- **Raisons** : leçon AUEB (voir les notes de travail (non publiées)) : une métrique automatique se manipule, il faut la confronter à un humain ; un juge de même taille que le modèle jugé juge mal.
- **Complément (18 décembre 2026, Q15, décision de l'utilisateur)** : critère durci selon le livre 2606.24937 (p. 360, 371) : accord ≥ 80 % **et** κ de Cohen ≥ 0,6, sur **30** réponses relues (au lieu de 20), tirées pour couvrir tous les types. Le κ corrige l'accord du hasard : sans lui, un juge qui dit toujours « bon » paraît fiable quand la plupart des réponses sont bonnes.

## D-031 : Deux LLM de réponse mesurés : `qwen2.5:3b` et un modèle plus gros sur une machine à GPU

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Décision** : `qwen2.5:3b` reste la référence ; un modèle plus gros est mesuré sur une machine à GPU via l'option `--model` (T-049).
- **Raisons** : tranche la réserve 2 de D-022 : savoir si les 10 refus à tort viennent du petit modèle ou du pipeline.

## D-032 : Un lot séparé de 3 textes nouveaux, mesuré à part

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Contexte** : comptage grossier des mentions « article N » et des renvois vers d'autres textes dans `corpus/processed/` : assez de renvois réels dans les 6 textes pour 10 questions `renvoi`. Les nouveaux textes servent donc à observer le système quand le corpus grandit, pas à combler un manque.
- **Décision** : les 60 questions de test portent sur les 6 textes actuels (scores comparables à la phase 2). Un lot séparé de 3 textes est ajouté ensuite, avec 10 à 15 questions marquées et mesurées à part, dans cet ordre : Instruction n° 010-09-2017 (seuil de déclaration des espèces à la CENTIF, `version` et `piège` face à LBC-02) ; Directive n° 02/2015/CM/UEMOA (ancien régime, `version`) ; Règlement n° 14/2002/CM/UEMOA (gel des fonds, `multi-textes`). Textes trouvés par recherche web le 18 décembre 2026 ; statut en vigueur **non vérifié**, à contrôler sur la fiche officielle au téléchargement (manuel, par l'utilisateur).
- **Raisons** : ne pas changer le corpus sous le jeu de test en construction (même piège que D-023) ; un lot séparé montre l'effet de la croissance du corpus sans brouiller la comparaison.
- **Alternatives écartées** : rester sur 6 textes seulement ; ajouter les textes avant d'écrire le test ; élargir à un autre domaine (prudentiel). Écartée aussi : l'Instruction 008-05-2015 (monnaie électronique), hors LBC/FT.

## D-033 : Répartition des 60 questions de test par type

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Décision** : `simple` 8, `synonyme` 10, `multi-textes` 10, `renvoi` 10, `version` 8, `piège` 6, `refus` 8. Le jeu de réglage (30) reste tel quel.
- **Raisons** : au moins 8 questions pour chaque type qui décide d'une architecture (`renvoi` pour le graphe, `multi-textes` pour la recherche en plusieurs étapes, `refus` pour le seuil) ; `synonyme` est le premier type en échec.

## D-034 : Questions générées par un LLM : jusqu'à 70 %, par un modèle distinct, sur un contexte vierge

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Décision** : jusqu'à 70 % des questions de test sont générées par un modèle **différent du juge et du LLM de réponse**, sans autre contexte que le passage source, avec un prompt qui demande des questions difficiles (`synonyme`, `piège`, niveau 3). Chaque question est ensuite « évoluée » en profondeur (une contrainte ou une étape de plus), filtrée des quasi-doublons, relue par l'utilisateur, et marquée dans une colonne `origine` (`main` / `llm-relu`). Au moins 30 % sont écrites à la main, dont tous les `refus`.
- **Raisons** : gain de temps ; livre 2606.24937 : évolution et filtrage (p. 361-362), biais d'auto-préférence si le même modèle génère et juge (p. 363). Les `refus` générés « hors corpus » ne seraient vérifiables par personne.
- **Alternatives écartées** : au plus 50 % et types difficiles écrits à la main (proposition initiale, jugée trop lente) ; questions uniquement manuelles.
- **Conséquences** : comparer les scores par `origine` ; un grand écart signale des questions générées trop faciles.

## D-035 : Règle de décision pour la recherche en plusieurs étapes

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur, règle fixée avant la mesure.
- **Décision** : tester d'abord la **recherche par texte** (les meilleurs passages de chaque texte, au lieu des 10 meilleurs tous textes confondus). La recherche en plusieurs étapes (chercher, lire, relancer sur ce qui manque) n'est retenue que si, après la recherche par texte, le recall@10 des `multi-textes` reste sous 0,70 **et** à plus de 0,15 sous celui des `simple`.
- **Raisons** : la solution la plus simple d'abord ; seuils écrits avant la mesure (comme D-005).

## D-036 : La phase 3 est une phase de diagnostic : décisions sur les 90 questions, confirmation sur un nouveau lot

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur, précise D-024.
- **Contexte** : le livre 2606.24937 (p. 374) veut un jeu de test qui ne serve à aucune décision ; mais 30 questions de réglage ne suffisent pas à classer les échecs.
- **Décision** : le codage ouvert et les décisions de la phase 3 portent sur les 90 questions, et c'est écrit. Les scores de la v0.1 sont publiés avec la mention « jeu ayant servi au diagnostic ». Un nouveau lot de test (celui de la v1 du benchmark, D-025) confirme les choix en phase 4.
- **Raisons** : utiliser toutes les données quand on en a le plus besoin ; honnête parce que déclaré ; s'accorde avec la v1 déjà prévue.
- **Alternatives écartées** : décider sur les 30 de réglage seulement (statistiquement trop faible) ; redécouper en 45 + 45.
- **Conséquences** : les réglages fins (seuils) restent faits sur le jeu de réglage ; seules les décisions d'architecture utilisent les 90.

## D-037 : Un écart entre deux runs ne compte que si le bootstrap apparié l'établit

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Décision** : toute comparaison de runs donne l'intervalle de confiance à 95 % de l'écart par bootstrap apparié (mêmes questions tirées pour les deux runs). Une variante n'est adoptée que si cet intervalle exclut 0 ; sinon : « pas de différence démontrée ».
- **Raisons** : une question pèse encore environ 0,017 de recall@10 sur 60 ; sans intervalle, on prend le hasard du jeu pour un gain.

## D-038 : Expérience sur les refus à tort : prompt, sortie JSON, décodage contraint, modèle plus gros

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur, traite la réserve 2 de D-022.
- **Décision** : sur le jeu de réglage, avec prédiction écrite avant (règle 8), comparer : le prompt actuel ; un prompt qui demande une sortie JSON ; le **décodage contraint** (le moteur n'autorise que des sorties conformes à un schéma JSON) ; le modèle plus gros sur une machine à GPU (D-031). Le seuil de refus est recalibré ensuite.
- **Raisons** : les refus à tort viennent surtout du format « [1] » seul de `qwen2.5:3b` ; le décodage contraint supprime ce problème à la source au lieu de le demander poliment au modèle.
- **Conséquences** : l'idée d'ontologie (proposée en même temps par l'utilisateur) est rattachée à la décision sur le graphe (Q16), pas à cette expérience.

## D-039 : Rejuger le reranker et la recherche hybride sur le jeu étendu

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Décision** : dans l'ordre : exclusion des dispositions non citables (D-019), puis le reranker par-dessus, puis la recherche hybride (D-018) ; chaque essai jugé selon D-037.
- **Raisons** : ces refus ont été prononcés sur 28 questions.

## D-040 : Versions par métadonnées, graphe léger des renvois comme seule décision de graphe en phase 3

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Contexte** : l'intuition de l'utilisateur (« réglementation et versions demandent renvois et graphes ») couvre deux besoins distincts.
- **Décision** :
  1. **Versions** : le lien de remplacement est déjà dans `corpus/inventaire.csv` (`statut`, `remplace_par`), lu par le registre (D-016). Aucune architecture nouvelle : les 8 questions `version` mesurent si l'assistant s'en sert.
  2. **Graphe léger des renvois** (table « article A → article B » extraite par motifs, sans LLM ; B ajouté au contexte quand A est trouvé) : retenu seulement si au moins un tiers des échecs de recherche viennent d'un renvoi **et** si la recherche lexicale des numéros d'article (D-018) ne les corrige pas ; contre-vérification par la grille du skill `rag-architect` (4 oui sur 6).
  3. **GraphRAG complet et ontologie** (entités et relations extraites par LLM) : piste pour plus tard, ouverte seulement si le graphe léger ne suffit pas.
- **Raisons** : la solution la plus simple d'abord ; une extraction par LLM peut inventer des liens (règle 1) ; règle écrite avant la mesure.
- **Alternatives écartées** : GraphRAG complet d'emblée ; aucune règle (décider à l'intuition).

## D-043 : Test des signes en plus du bootstrap apparié (complète D-037)

- **Statut** : acceptée (18 décembre 2026), décision de l'auteur.
- **Contexte** : l'audit du ticket 04 montre que le bootstrap par percentiles est indulgent sur 28 questions aux scores discrets : 4 questions gagnées et aucune perdue donnent « différence démontrée », alors que le test des signes exact donne p = 0,125.
- **Décision** : pour chaque métrique, la comparaison rend aussi le test des signes exact bilatéral (questions gagnées contre perdues, égalités écartées). Une différence n'est « démontrée » que si l'intervalle du bootstrap exclut 0 **et** si p < 0,05. Le bootstrap reste pour la taille de l'écart.
- **Raisons** : le test des signes est exact, sans hypothèse de loi, adapté aux écarts discrets et aux nombreuses égalités ; il corrige l'indulgence du bootstrap sans le remplacer.
- **Conséquences** : critère plus strict pour D-039 (rejugement du reranker et de l'hybride) ; avec peu de questions qui changent, une différence sera rarement démontrée sur 28 ou 30 questions. Pas de correction pour comparaisons multiples (trois métriques), point resté ouvert.

## D-046 : Format de sortie du LLM configurable ; nouveaux motifs de refus (ticket 08, phase 3)

- **Statut** : implémentée le 20 décembre 2026 (ticket 08), après points de test validés par l'auteur ; complète D-017 et applique D-038.
- **Contexte** : « [1] » seul ou du texte sans marqueur étaient classés « réponse vide » ou « citations invalides », ce qui mélange des causes différentes ; le découpage en phrases par marqueurs est fragile.
- **Décision** : le format de sortie est un choix de configuration (`--format marqueurs|json|json-contraint`, défaut `marqueurs`, consigné dans `config.yaml`, `prompt_sha` et `config_sha` ; les runs existants gardent leurs empreintes). Le JSON `{"abstention", "affirmations": [{"texte", "passages"}]}` est converti dans la même forme que les marqueurs puis validé par le même code ; le contrat de l'enveloppe ne change pas. Nouveaux motifs : `oubli de citer` (« [1] » seul, texte sans aucun marqueur, ou JSON dont aucune affirmation n'a de texte ou de passage) ; `JSON invalide : …` (JSON illisible, clé absente, mauvais type, numéro de passage hors de la liste). `réponse vide` ne reste que pour une sortie vide ou faite de blancs. Écart assumé : un numéro hors liste est un refus en JSON, mais seulement une citation invalide en marqueurs (D-038 : en JSON, la forme est garantie par le schéma, un numéro hors liste est donc une sortie malformée). L'abstention JSON est prioritaire : `abstention: true` donne `abstention du LLM` même avec des affirmations. Une seule clôture markdown ```json … ``` autour de l'objet est tolérée ; tout autre texte autour reste `JSON invalide`.
- **Raisons** : un motif doit dire ce qui a échoué pour que les refus se comptent par cause ; le décodage contraint (schéma passé à Ollama, champ `format`) élimine les JSON mal formés sans dépendance en plus (D-004).
- **Conséquences** : les refus « réponse vide » des runs antérieurs correspondent en grande partie à « oubli de citer » aujourd'hui ; un run `json` n'est comparable à un run `marqueurs` qu'en le disant (prompt différent). L'effet du format sur les scores reste à mesurer.

## D-047 : Claude, au contexte vierge, comme générateur de questions

- **Statut** : acceptée (20 décembre 2026), décision de l'auteur.
- **Contexte** : le ticket 10 demande un modèle générateur distinct du juge et du LLM de réponse (D-034). Le Mac (8 Go de RAM, environ 8 Go de disque libres) ne porte pas un gros modèle ; un modèle de 27 milliards de paramètres sur une machine à GPU demande un run séparé.
- **Décision** : les questions candidates sont générées par Claude (Anthropic), via un sous-agent au contexte vierge qui ne voit que le prompt du générateur (la disposition et la consigne). Le nom du modèle est écrit dans la colonne `modele_generateur`. C'est un écart à D-004 et à la règle 5 (modèles locaux), accordé explicitement par l'utilisateur, limité à cet outil d'annotation : le pipeline évalué reste local.
- **Raisons** : outil d'annotation, pas composant du système ; meilleure qualité de questions sans téléchargement ni disque ; Claude est d'une autre famille que le LLM de réponse (`qwen2.5:3b`) et que le juge (modèle ouvert sur une machine à GPU, ticket 14), donc pas de biais d'auto-préférence (D-034).
- **Alternatives écartées** : `gemma3:4b` ou `llama3.2:3b` sur le Mac (questions difficiles plus faibles) ; un modèle de 27 milliards de paramètres sur une machine à GPU (possible plus tard, demande un run et peut ne pas tenir sur une P100 de 16 Go).
- **Conséquences** : la relecture de chaque candidate par l'utilisateur reste obligatoire (D-027, règle 1). Le passage de la disposition au sous-agent envoie un texte public du corpus à l'API d'Anthropic. Le juge ne doit pas être un modèle Claude.

## D-048 : `qwen2.5:14b` comme second modèle de réponse, sur une machine à GPU

- **Statut** : acceptée (22 décembre 2026), décision de l'auteur ; applique D-031.
- **Contexte** : il faut savoir si les 10 refus à tort sur 28 du run `reponse` viennent de la taille de `qwen2.5:3b` ou du pipeline. La machine à GPU avait déjà `qwen3.5:9b` et `qwen3.5:27b`.
- **Décision** : `qwen2.5:14b` (14,8 milliards de paramètres, quantification Q4_K_M, 9,0 Go, licence Apache 2.0). `qwen2.5:3b` est refait dans le même job, sur le même GPU (D-020).
- **Raisons** : même famille que le modèle actuel, donc c'est surtout la taille qui change ; tient sur une 3090 (24 Go).
- **Alternatives écartées** : `qwen3.5:9b` et `27b`, d'une autre génération (l'effet de la taille et celui du modèle seraient mêlés) ; un défaut signalé d'Ollama (ticket ollama/ollama 14645, non vérifié ici) leur ferait ignorer le schéma JSON quand le raisonnement est coupé, ce qui gênerait le ticket 09.
- **Conséquences** : les poids occupent 9 Go sur une machine à GPU. Le Mac garde `qwen2.5:3b` par défaut.

## D-049 : Mesurer les citations exactes, l'abrogé non signalé et les réponses mixtes

- **Statut** : acceptée (22 décembre 2026), points de test validés par l'auteur.
- **Contexte** : une citation « valide » désigne un passage fourni et citable, pas forcément le bon article. Et dans le run `reponse`, 6 des 18 réponses gardées contiennent « je ne sais pas » : le refus par abstention ne les voit pas, donc 10 refus à tort sur 28 est un minimum.
- **Décision** :
  1. **citation exacte** : source citée, distincte, d'une réponse gardée, qui couvre un des attendus (même texte et même article) ; part calculée sur les questions qui ont des attendus ;
  2. **abrogé non signalé** : réponse gardée qui cite un texte abrogé sans que son texte contienne « abrog » ;
  3. **réponse mixte** : réponse gardée qui contient « je ne sais pas » ; comptée à part, sur les questions à répondre comme les refus à tort ; elle ne change ni le refus ni l'enveloppe ;
  4. l'expérience du ticket 09 se lit sur les refus à tort **et** les réponses mixtes.
- **Raisons** : en JSON, l'abstention est un champ à part ; une réponse mixte peut y devenir un refus, et le nombre de refus à tort monterait sans que l'assistant réponde moins bien.
- **Alternatives écartées** : transformer dès maintenant les réponses mixtes en refus (changerait le système pendant qu'on le mesure ; Q002, par exemple, donne ensuite une réponse).
- **Conséquences** : les métriques de la phase 2 ne changent pas. Limites : « n'est pas abrogé » compte comme signalé ; une autre formule d'abstention n'est pas vue.

## D-050 : Garder les marqueurs ; le 14B comme modèle de réponse sur une machine à GPU ; ne pas passer le 3B en JSON

- **Statut** : acceptée (22 décembre 2026), décision de l'auteur. Aucun changement de code : les valeurs par défaut étaient déjà celles-ci.
- **Contexte** : ticket 09, quatre variantes sur le jeu de réglage, même GPU (`experiments/reponse-3b-cluster/notes.md`). Refus à tort sur 28 : A (3B, marqueurs) 11 ; B (3B, JSON) 3 ; C (3B, décodage contraint) 2 ; D (14B, marqueurs) 2. Les trois baisses sont démontrées (D-037, D-043).
- **Décision** :
  1. le format par défaut reste `marqueurs` ;
  2. `qwen2.5:14b` devient le modèle de réponse de référence sur une machine à GPU ; `qwen2.5:3b` reste celui du Mac (8 Go), présenté comme une version dégradée ;
  3. le seuil de refus reste 0,50, provisoire : recalibré avec la même règle, il ne change pas.
- **Raisons** : en JSON, le 3B cite un texte abrogé sans le dire 3 à 4 fois (0 pour A et D), et 5 des 8 ou 9 réponses gagnées sont fausses ou à côté à la lecture. Donner une règle abrogée comme en vigueur est l'erreur la plus grave (D-019). Le 14B refuse aussi peu, sans ce défaut.
- **Réserves** : la hausse de l'abrogé non signalé (0 contre 3 ou 4) n'est pas démontrée statistiquement ; la justesse est lue par l'agent, pas mesurée.
- **Alternatives écartées** : adopter C (meilleur sur les seuls refus à tort, mais plus d'erreurs) ; tester d'abord une variante E, `qwen2.5:14b` en décodage contraint (piste gardée pour plus tard, non mesurée).
- **Conséquences** : la réserve 2 de D-022 trouve sa cause : le petit modèle, par son format puis par sa lecture des passages. Une baisse des refus à tort ne suffit plus pour adopter une variante.

## D-052 : Le graphe des renvois et GraphRAG restent fermés jusqu'aux 90 questions

- **Statut** : acceptée (23 décembre 2026), décision de l'auteur. Applique D-036 et D-040, sans les modifier.
- **Contexte** : classement des échecs sur les 30 questions de réglage (`notes/codage-echecs/rapport.md`). Un renvoi non suivi explique 2 ou 3 échecs de recherche sur 9 (22 à 33 %), ou 33 à 50 % sans les 3 attendus douteux : le tiers de D-040 est atteint ou non selon la lecture. Avec 5 passages, ajouter les articles cités ne complète la recherche que pour Q008.
- **Décision** : ne construire ni essayer aucun graphe avant le codage des 90 questions (tickets 16 et 19). Prochaine étape : le lot 1 du test (ticket 11).
- **Raisons** : aucune réponse insuffisante ne serait corrigée de façon prévisible ; le jeu n'a qu'une question `renvoi`, trop peu pour démontrer un gain (D-043).
- **Alternative écartée** : essayer dès maintenant l'ajout automatique des articles cités.
- **Conséquences** : le jeu de test doit contenir des questions `renvoi` qui ne nomment pas l'article ; la règle de D-040 sera appliquée au ticket 19.

## D-054 : Source des chiffres : les tableaux prédéfinis d'EDEN

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : la phase 4 demande une base de statistiques publiques. EDEN, l'entrepôt de données de la BCEAO, est public ; `edenpub.bceao.int` répond aux requêtes ordinaires, contrairement à ce que les règles internes du projet note pour les PDF de bceao.int.
- **Décision** : télécharger des tableaux prédéfinis en HTML, avec leurs métadonnées, lentement (2 s entre deux requêtes) et avec un plafond de volume ; les garder hors de Git ; versionner un manifeste (tableau, paramètres, date, taille, empreinte SHA-256).
- **Raisons** : chaque série porte son code, son unité, sa magnitude et sa source ; aucune transcription à la main ; les mentions légales de bceao.int autorisent la réutilisation avec exactitude, source citée et modification signalée.
- **Alternatives écartées** : annuaire statistique en PDF (extraction de tableaux fragile) ; saisie à la main (erreurs, peu de données) ; données de la Banque mondiale ou d'AFRISTAT (pas la source officielle de la BCEAO).
- **Conséquences** : une révision des données par la BCEAO change les réponses : la date d'extraction s'affiche avec chaque réponse. Pas de licence propre à EDEN trouvée : à confirmer avant toute publication.

## D-055 : Base SQLite en format long, un fichier à une seule table offert au LLM

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : EDEN décrit des milliers de séries (un code par pays et par indicateur) ; le LLM local est petit (`qwen2.5:3b`).
- **Décision** : deux fichiers. `bceao.sqlite` : tables normalisées `pays`, `tableau`, `indicateur`, `observation`, avec les valeurs exclues marquées (D-057), jamais ouvert par une requête du LLM. `stats.sqlite` : **une seule vraie table** `stats` (`pays`, `code`, `indicateur`, `annee`, `mois`, `valeur`, `unite`), sans les valeurs exclues, seul fichier que le LLM interroge. L'indicateur est désigné par son **code**, choisi parmi des candidats trouvés par recherche, jamais par un `LIKE` sur le libellé.
- **Raisons** : aucune jointure à écrire ; un nouveau tableau n'ajoute pas de colonne, donc pas de changement de consigne ; un code se contrôle exactement.
- **Alternatives écartées** : une vue `stats` dans la base complète (première idée ; un audit a prouvé qu'une requête `WITH stats AS (SELECT * FROM observation)` contournait le contrôleur d'accès) ; une table large par tableau (des dizaines de colonnes à noms cryptés, schéma trop long pour la consigne) ; DuckDB ou PostgreSQL (dépendance de plus pour quelques dizaines de milliers de lignes ; SQLite est dans Python et offre un contrôleur d'accès, `set_authorizer`) ; aucun SQL, un simple formulaire rempli par le LLM (plus sûr mais incapable de classements et de calculs ; reste un repli possible).
- **Conséquences** : les calculs entre indicateurs demandent une auto-jointure : hors des 20 premières questions.

## D-056 : Le LLM écrit la requête, jamais le chiffre ; refuser au moindre doute

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : un chiffre faux présenté comme officiel est l'erreur la plus grave (même raisonnement que D-050 pour un texte abrogé).
- **Décision** :
  1. la réponse est composée par le code à partir des lignes rendues par la base, avec unité, période, source et date d'extraction ;
  2. la requête s'exécute sur une connexion en lecture seule, avec contrôleur d'accès (table `stats` seulement, fonctions en liste blanche, pas de récursion), une seule instruction, durée, nombre de lignes et taille des chaînes plafonnés ;
  3. contrôles sans LLM, sur les **données** et pas seulement sur le texte de la requête : le code relit lui-même dans `stats` les valeurs de l'indicateur choisi pour les pays et les périodes de la question ; il refuse s'il en manque une ; chaque nombre rendu par la requête doit être une de ces valeurs, ou leur somme, moyenne, minimum, maximum ou écart ; le sens d'un superlatif (« plus élevé », « plus faible ») est contrôlé ; l'indicateur doit venir des candidats ;
  4. tout échec est un refus au motif explicite, avec la requête affichée.
- **Raisons** : chaque contrôle est testable sans modèle ; une question mal comprise donne un refus plutôt qu'un chiffre.
- **Alternatives écartées** : laisser le LLM rédiger la réponse (peut déformer un nombre) ; analyser le SQL par expressions régulières seulement (contournable : `annee<>2023` contient bien 2023, `valeur*10` aussi) ; plusieurs essais corrigés par le LLM (à mesurer plus tard, change le taux de refus).
- **Conséquences** : des refus à tort attendus avec le petit modèle ; ils se mesurent à part des réponses fausses.

## D-057 : Exclure de la base les valeurs manifestement fausses de la source, sur une liste relue

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : une quinzaine de séries d'EDEN ont des valeurs qui contredisent leur propre unité ou leurs voisines (`corpus/stats/reserves.csv`). Exemple : « créances sur les autres secteurs, en % du PIB » vaut 27,4 pour l'UEMOA en 2022, puis 34 319,3 en 2023.
- **Décision** : ces valeurs restent dans `observation` avec une marque, mais n'entrent pas dans la table `stats` : la question reçoit un refus `donnée absente` qui dit pourquoi. Aucune valeur n'est corrigée.
- **Raisons** : corriger serait inventer un chiffre officiel ; le donner tel quel serait trompeur ; les mentions légales demandent de reproduire avec exactitude.
- **Alternatives écartées** : corriger (diviser par le PIB, multiplier par 100) ; donner la valeur avec un avertissement (un chiffre faux se recopie sans son avertissement) ; exclusion automatique par règle (une vraie rupture économique serait effacée).
- **Conséquences** : la liste est courte et relue ; un outil signale les autres cas (ticket 07 de la phase 4). Ces écarts pourraient être signalés à la BCEAO par l'utilisateur, s'il le souhaite.

## D-058 : Reprendre des morceaux génériques de `NL2SQL_PROJECT`

- **Statut** : acceptée (25 décembre 2026).
- **Contexte** : `NL2SQL_PROJECT` est un autre projet personnel de l'auteur, non publié (commit `ff6e5fa`, 300 tests) : il répond en français à des questions sur une base fictive, avec des données synthétiques.
- **Décision** : reprendre seulement du code générique, adapté, avec sa provenance écrite en tête de fichier :

  | Repris | Pour quoi |
  | --- | --- |
  | `guard.py` : filtre des questions (écriture, SQL, changement de règles) | refus tôt, sans appel au LLM |
  | `generation/generator.py` : idée de la boucle de réparation avec un message qui dit quoi écrire (leçon B11) | un seul nouvel essai ; la requête réparée repasse tous les contrôles |
  | `eval/compare.py` : idées du comparateur (tolérance, colonnes en plus) | évaluation (ticket 06) |
  | `audit.py` : idée du journal en ajout seul, rejouable | la trace du dépôt en tient déjà lieu ; format gardé |
  | `completeness.py` : « périodes disponibles : … » dans un refus | motif de refus utile |

- **Repris aussi, sur demande de l'utilisateur** : `verification/validator.py`, vérificateur sur l'arbre syntaxique (`sqlglot` 30.30.0, licence MIT, pur Python), adapté au dialecte SQLite et à la table unique `stats`. Il s'ajoute au contrôleur d'accès de SQLite et au contrôle par les données : trois couches, chacune testée seule. `sqlglot` a été copié depuis l'environnement local de `NL2SQL_PROJECT`, sans téléchargement, et ajouté à `requirements.txt`.
- **Non repris** : l'ontologie (l'utilisateur confirme qu'elle sera différente : `libelles.csv` et `synonymes.csv` en tiennent lieu), les données, le glossaire et le jeu d'or (métier bancaire, sans rapport) ; la règle « une requête sans ligne vaut 0 » (B9), contraire à D-056 : ici, pas de donnée veut dire refus.
- **Raisons** : gain de temps sur ce qui est testé ; aucune donnée ni aucun terme métier repris.
- **Alternatives écartées** : tout écrire à neuf (consigne levée) ; importer le projet comme dépendance (pile Oracle et interface `streamlit` pour peu d'usage).
- **Conséquences** : la provenance est écrite en tête de chaque fichier repris.

## D-059 : Routeur par règles écrites, avant tout modèle

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : la phase 5 demande d'envoyer chaque question vers les textes, les chiffres ou les deux. Le modèle local (`qwen2.5:3b`) répond en une vingtaine de secondes et refuse parfois à tort.
- **Décision** : le routeur est du code : signaux de vocabulaire et indicateurs reconnus par le module des chiffres. Un modèle n'est essayé que si ces règles échouent sur un lot de contrôle écrit sans les connaître.
- **Raisons** : immédiat, sans coût, chaque choix a une raison affichable ; la solution la plus simple d'abord (même logique que D-035).
- **Alternatives écartées** : classification par LLM (lente ici, difficile à expliquer) ; classification par similarité d'embeddings (demande des exemples étiquetés, seuil à régler) ; toujours interroger les deux modules (deux fois plus lent, réponses parasites).
- **Conséquences** : la limite connue est la paraphrase ; le lot de contrôle sert à la voir.

## D-060 : Lecture complète de la question, ou refus qui nomme le mot non compris

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : les 20 questions de réglage passaient toutes, sans modèle, mais un audit a montré que la lecture de la question se trompait en silence sur d'autres tournures : « le plus bas » lu « le plus élevé », « sauf le Mali » lu « le Mali », « taux de chômage » lu « taux d'investissement ». Le contrôle par les données (D-056) validait ensuite le mauvais calcul, puisqu'il partait de la même lecture. Sur 18 questions de contrôle ayant une réponse, écrites par l'auditeur sans connaître les règles : 2 bonnes séries, 9 autres séries, 7 refus.
- **Décision** :
  1. chaque mot de la question est attribué à une règle (pays, période, opération, indicateur, mot outil d'une liste fermée). Un mot sans règle entraîne un refus `question non comprise` qui le nomme et propose les trois séries les plus proches, sans chiffre ;
  2. contrôle inverse : le nom principal de la série choisie doit être demandé par la question ou par un synonyme (« PIB » ne suffit pas pour « Recettes fiscales, en % du PIB ») ;
  3. les deux contrôles portent sur la série **choisie par la requête**, donc aussi sur le choix du modèle ;
  4. par défaut, « taux d'inflation » désigne la moyenne annuelle, indice global ; le glissement annuel se demande en toutes lettres ou avec un mois.
- **Raisons** : un chiffre faux est plus grave qu'un refus ; une seule règle, facile à expliquer, au lieu d'une liste de cas ; le refus dit à l'utilisateur quoi reformuler.
- **Alternatives écartées** : allonger la liste des cas mal lus (ne finit jamais) ; racine de mots à longueur fixe (confond crédits et créditeurs) ; confier la lecture au modèle seul (l'erreur ne serait plus visible).
- **Conséquences** : davantage de refus sur des questions correctes. Le nombre de refus à tort devient la mesure à suivre ; il se réduit par du vocabulaire du domaine dans `synonymes.csv`, jamais par une règle écrite pour une question de contrôle.

## D-061 : Question non comprise : proposer des séries par le sens, à confirmer avant tout chiffre

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : depuis D-060, plus aucune des 18 questions familières du lot de contrôle ne reçoit un chiffre d'une autre série (9 avant), mais les 18 sont refusées. Essai du même jour, sans valeur de résultat : en comparant le sens de la question à celui des 216 libellés (`bge-m3`, déjà installé), la bonne série est première pour 7, dans les 3 premières pour 10 et dans les 5 premières pour 13. Aucun seuil de score ne sépare les questions à refuser des autres.
- **Décision** : quand la question n'est pas comprise, l'outil propose jusqu'à 5 séries, chacune écrite comme une question complète que ses règles savent lire (« Taux de croissance réel du PIB : Côte d'Ivoire, 2022 »). Le chiffre n'est calculé qu'après le choix de l'utilisateur. Sans `bge-m3`, les propositions viennent de la recherche par mots.
- **Raisons** : la recherche par le sens se trompe trop souvent pour répondre seule (première dans 7 cas sur 18), mais assez peu pour proposer ; l'utilisateur voit ce qui a été compris ; le contrôle des chiffres ne change pas.
- **Alternatives écartées** : répondre avec la première série trouvée (un chiffre faux présenté comme juste) ; allonger les synonymes à partir du lot de contrôle (il ne mesurerait plus rien) ; laisser `qwen2.5:3b` choisir parmi 216 libellés (lent, choix invisible).
- **Conséquences** : une question familière demande un geste de plus. L'évaluation compte à part « bonne série proposée ».

## D-062 : Question mixte : rien de perdu, contexte repris pour les chiffres seulement

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : l'audit du routeur a montré deux fautes graves. « Au Mali, quelle amende…, et combien de déposants comptait la microfinance en 2022 ? » donnait le chiffre de l'Union ; « Quel est le taux d'inflation au Mali et quelle amende… » perdait la demande de chiffre sans le dire.
- **Décision** : un indicateur et une règle dans la même question donnent toujours `mixte`. Le pays, l'année ou le mois, s'il est unique dans la question, est ajouté à la partie chiffres et montré ; s'il y en a plusieurs, l'outil demande de préciser. Rien n'est ajouté à la partie textes. Si la coupe n'est pas nette, les textes reçoivent la question entière et les chiffres disent qu'ils n'ont pas pu isoler leur question. Chaque partie affiche la question qu'elle a reçue.
- **Raisons** : le lecteur voit ce qui a été compris ; les textes de l'UMOA valent pour tous les États, un pays ou une année ajoutés fausseraient la recherche ; la lecture stricte des chiffres (D-060) refuse de toute façon une question entière.
- **Alternatives écartées** : faire découper la question par un modèle (lent ici, erreur invisible) ; refuser toute question mixte (la phase 5 perd son objet) ; envoyer la question entière aux deux modules (les chiffres refusent toujours).
- **Conséquences** : réponses plus longues à lire ; le lot de contrôle du 25 décembre, passé avant ces règles, ne les mesure pas.

## D-063 : Interface locale avec la bibliothèque standard de Python

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : la phase 6 demande une interface unique. La démo publiée est une page statique de réponses enregistrées ; elle ne répond pas à une question nouvelle.
- **Décision** : un petit serveur local (`http.server`, `127.0.0.1` seulement) et une page sans bibliothèque, au style de la démo. Il ne calcule rien : il appelle le routeur et affiche son enveloppe.
- **Raisons** : rien à installer, donc une démonstration qui ne casse pas ; peu de code à défendre ; données et questions restent sur le poste (D-004).
- **Alternatives écartées** : Streamlit ou Gradio (rapides à écrire, mais dépendances lourdes et mise en page peu maîtrisée) ; FastAPI avec une application web (utile pour plusieurs utilisateurs, pas ici) ; interface en ligne (demande un hébergement et un modèle distant, donc l'accord de l'utilisateur).
- **Conséquences** : une question à la fois, un seul utilisateur ; une mise en ligne demanderait un autre serveur.

## D-064 : Deux lots de tableaux : le premier garde la priorité, et rien d'ambigu ne se choisit en silence

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : 7 tableaux EDEN s'ajoutent aux 12 premiers : 560 séries au lieu de 215 lisibles. Les libellés se ressemblent (« dépenses de l'État », « crédits », « solde »), et une question déjà bien lue pourrait basculer vers une série voisine.
- **Décision** : à lecture égale, une série du premier lot (indicateurs principaux) passe avant une série du second (détails) ; un détail doit être nommé ; plusieurs détails possibles donnent un refus. Des métadonnées vides chez un pays sont complétées par celles d'un autre pays pour la même série. Une année de base d'indice n'est écrite que si les données la prouvent (indice égal à 100 en 2023 partout). 1 281 valeurs de plus sont exclues avec motif (D-057).
- **Raisons** : les questions courantes portent sur les indicateurs principaux ; 994 questions fabriquées à partir des libellés du premier lot donnent les mêmes séries avant et après.
- **Alternatives écartées** : une base par lot (l'utilisateur devrait savoir laquelle interroger) ; toutes les séries à égalité (bascules muettes) ; seulement le premier lot (pas de commerce extérieur détaillé, de crédits par branche ni de taux des banques).
- **Conséquences** : `lot` devient une donnée de lecture, pas seulement de téléchargement.

## D-065 : Signes et valeurs incohérentes de la source : refuser plutôt que tromper

- **Statut** : proposée (25 décembre 2026), à confirmer par l'auteur.
- **Contexte** : l'audit du second lot a trouvé les valeurs copiées sans écart, mais des réponses trompeuses, parce que la source écrit les importations en négatif, change le signe du financement de l'État selon les années, met 0 pour une donnée absente, et donne parfois une partie plus grande que son total. « Quel pays avait les importations de produits pétroliers les plus élevées ? » répondait la Guinée-Bissau au lieu de la Côte d'Ivoire.
- **Décision** : une série toujours négative se classe par sa grandeur, et la réponse le dit. Une série qui change de signe, hors soldes, taux et variations, se lit année par année mais ne se classe pas et ne donne pas d'écart. Des règles écrites proposent les exclusions : bloc pays-année dont une partie dépasse le total, taux d'intérêt nul, taux isolé, poste du budget à 0 entre des années normales, agrégat de l'Union incompatible avec la somme des États. La base complète garde toutes les valeurs.
- **Raisons** : une copie exacte d'une source incohérente reste une réponse fausse pour le lecteur ; un refus motivé coûte moins qu'un mauvais classement ; des règles sont vérifiables, une liste de cas ne l'est pas.
- **Alternatives écartées** : corriger les signes et les valeurs (ce serait inventer une statistique) ; afficher tout avec un avertissement (peu lu, et le classement resterait faux) ; retirer les sept tableaux (perd les crédits par branche et le commerce extérieur, qui sont sains).
- **Conséquences** : des questions légitimes seront refusées. Les anomalies sont une liste utile à signaler à la BCEAO, sur décision de l'utilisateur.

## D-066 : Compléter la question par les termes de la loi avant la recherche

- **Statut** : piste acceptée par l'auteur (25 décembre 2026) ; table et règle d'acceptation proposées. **Mesurée le 25 décembre 2026 : règle respectée**, gain non démontré ([`vocabulaire`](../experiments/vocabulaire/notes.md)). **Non adoptée** : la règle ci-dessous était moins stricte que D-037 et D-043, qui demandent un gain démontré avant d'adopter une variante. L'option reste désactivée.
- **Contexte** : le vocabulaire pèse dans 4 des 9 échecs de recherche du jeu de réglage (Q009, Q012, Q027, Q028 ; `notes/codage-echecs/rapport.md`). `docs/glossaire.md` ne contient pas la plupart de ces mots. C'est l'étape 5 de l'échelle de les notes de travail (non publiées).
- **Décision** : une table versionnée, `corpus/vocabulaire.csv` (55 lignes), va du mot courant au terme de la loi, dans un seul sens. Chaque ligne nomme la disposition source ; un test vérifie que le terme et la preuve y sont écrits. Forme unique, fixée avant toute mesure : `question (terme ; terme)`. Seule la recherche reçoit la question complétée. Option `--vocabulary` de `src.eval.run`, sans BM25, reclassement ni cache.
- **Règle d'acceptation, écrite avant le run** : contre `nettoyage` refait le même jour sur la même machine, le recall@5 monte (la réponse n'utilise que 5 passages), et ni le recall@10, ni le MRR, ni le type `version` ne reculent. Sinon, refus.
- **Raisons** : la preuve de chaque équivalence se lit dans la loi ; la table se relit en quelques minutes ; aucun modèle de plus à charger sur 8 Go.
- **Alternatives écartées** : injecter les variantes du glossaire (« banque », « capital » ou « IF » se déclencheraient sur des questions déjà réussies) ; faire reformuler la question par le LLM (un appel de plus au modèle, lent sur 8 Go, résultat variable) ; réécrire les passages de l'index (à reconstruire à chaque mot ajouté).
- **Conséquences** : la table a été écrite en connaissant les échecs du réglage : 9 questions sur 30 sont touchées. Un gain sur ce jeu est un réglage, pas une preuve ; seules les 60 questions de test pourront le confirmer. Si elle est acceptée, recalibrer le seuil de refus avant de l'activer dans la ligne de commande et l'interface. Q012 ne sera sans doute pas réglée : il lui manque « organe exécutif », que la question ne suggère pas.

## D-067 : Retirer de la recherche les dispositions non citables

- **Statut** : essai demandé par l'auteur (25 décembre 2026) ; règle écrite avant la mesure. **Résultat : refusé selon cette règle**, aucun score ne change ([`citable`](../experiments/citable/notes.md)). À rejuger sur les réponses rédigées, puis sur le jeu étendu (D-039).
- **Contexte** : les 6 préambules ne peuvent pas être cités, mais occupent 31 des 300 premières places (30 questions, 10 résultats). D-019 prévoyait déjà de les retirer. L'option `--citable-only` les écarte avant la coupe, sans changer l'index.
- **Runs** : `citable` (option seule), puis `citable-vocabulaire` (avec D-066), contre `nettoyage-2026-12-25`, même machine, même jour.
- **Règle d'acceptation** : celle de D-066. Le recall@5 monte ; ni le recall@10, ni le MRR, ni le type `version` ne reculent. La combinaison n'est retenue que si elle ne fait pas moins bien que la meilleure des deux options seules sur le recall@5 et le recall@10.
