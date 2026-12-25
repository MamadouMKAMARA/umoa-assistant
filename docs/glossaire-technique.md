# Glossaire technique

Le vocabulaire technique du projet : recherche d'information, RAG, évaluation. Le vocabulaire réglementaire est dans [`glossaire.md`](glossaire.md).

Règle 11 des règles du projet (voir les notes de travail (non publiées), §6) : chaque terme technique est défini en une ligne à sa première utilisation, puis ajouté ici.

## Recherche d'information

| Terme | Définition en une ligne |
| --- | --- |
| Chunk | Morceau de texte indexé et retrouvé comme une unité (ici, idéalement un article ou une définition). |
| Chevauchement (overlap) | Nombre de caractères communs à deux chunks consécutifs, pour qu'une phrase coupée à la frontière reste entière dans l'un des deux. |
| Recherche exhaustive | Comparer la question à tous les chunks un par un, sans index approximatif ; exacte, et assez rapide pour quelques milliers de chunks. |
| Index | Structure qui permet de retrouver vite les chunks pertinents pour une question. |
| TF-IDF | Score lexical : un mot compte davantage s'il est fréquent dans le chunk et rare dans le corpus. |
| BM25 | Score lexical, amélioration de TF-IDF qui plafonne l'effet des mots répétés et tient compte de la longueur du chunk. |
| Recherche lexicale | Retrouver les chunks qui contiennent les mots de la question (BM25) ; forte sur les références exactes (« article 72 »). |
| Embedding | Vecteur de nombres qui représente le sens d'un texte ; deux textes proches par le sens ont des vecteurs proches. |
| Recherche dense | Retrouver les chunks dont l'embedding est le plus proche de celui de la question ; forte sur les synonymes. |
| Similarité cosinus | Mesure de proximité entre deux embeddings, selon l'angle entre les vecteurs (1 = même direction). |
| Bi-encodeur | Modèle qui calcule séparément l'embedding de la question et celui du chunk ; rapide, utilisé pour la recherche dense. |
| Cross-encodeur | Modèle qui lit la question et le chunk ensemble pour noter leur pertinence ; plus précis mais plus lent, utilisé pour le reranking. |
| Recherche hybride | Combiner recherche lexicale et recherche dense pour profiter des deux. |
| Expansion de requête | Ajouter à la question des mots équivalents avant la recherche (ici, les termes de la loi), sans changer la question donnée au modèle de réponse (D-066). |
| Fusion de classements | Méthode pour fusionner plusieurs classements en un seul, par une somme pondérée de scores normalisés ou par le rang (*Reciprocal Rank Fusion*, RRF). |
| Reranker | Modèle qui reclasse les premiers résultats d'une recherche, en général un cross-encodeur. |
| Tokenisation | Découper un texte en mots (ou en morceaux de mots) avant de les compter ; pour BM25, on choisit aussi la casse, les accents et les mots vides. |
| Mots vides | Mots très fréquents et peu informatifs (« le », « de », « et ») qu'on retire souvent avant une recherche lexicale. |
| IDF (fréquence inverse en documents) | Poids d'un mot dans BM25, d'autant plus fort que le mot apparaît dans peu de chunks. |
| k1 et b (BM25) | Paramètres de BM25 : k1 plafonne l'effet d'un mot répété dans le chunk (1,5 ici), b règle la pénalité des chunks longs (0,75 ici). |
| Élision | Contraction d'un mot par une apostrophe (« l' », « d' », « qu' ») ; la découpe en mots laisse une lettre seule, traitée comme mot vide. |
| Racinisation (*stemming*) | Réduction d'un mot à sa racine (« déclaration », « déclarer » → « déclar ») ; non utilisée au run `hybride`. |
| RRF (*Reciprocal Rank Fusion*) | Fusion de classements par le rang : chaque chunk reçoit la somme de 1/(k + rang) sur les listes où il figure (k = 60 par défaut). |
| Profondeur (`depth`) | Nombre de candidats demandés à chaque recherche avant la fusion (50 au run `hybride`), plus grand que les 10 gardés. |
| Réservoir de candidats | Liste des N premiers candidats transmis à l'étape suivante (fusion, reranker) ; son recall borne ce que l'étape suivante peut retrouver. |
| Surapprentissage (au jeu de test) | Régler des paramètres jusqu'à bien scorer sur les questions d'évaluation elles-mêmes : le score ne dit alors plus rien des questions nouvelles. |
| Expansion de requête | Ajouter à la question des termes équivalents (synonymes, termes du domaine) avant la recherche, pour rejoindre le vocabulaire du texte. |
| Top-k | Les k premiers résultats d'une recherche. |

## Modèles et apprentissage

| Terme | Définition en une ligne |
| --- | --- |
| LLM | Grand modèle de langage, qui génère du texte (ici, la réponse à partir des chunks retrouvés). |
| RAG | *Retrieval-Augmented Generation* : retrouver des passages, puis faire générer la réponse par un LLM à partir de ces passages. |
| Prompt | Texte complet envoyé au LLM : ici la consigne, les passages avec leurs en-têtes, puis la question. |
| Prompt système | Message de rôle « system » qui porte les règles permanentes, distinct du message de l'utilisateur. |
| Température | Part de hasard dans le choix des mots du LLM ; à 0, il prend toujours le mot le plus probable, donc la même question donne la même réponse. |
| Token | Morceau de mot (souvent 3 à 4 caractères en français) : l'unité que le LLM lit et produit, et en laquelle on compte la taille d'un prompt. |
| Fenêtre de contexte (`num_ctx`) | Nombre maximal de tokens que le LLM lit d'un coup ; au-delà, Ollama coupe le début du prompt. |
| Abstention | Le fait de répondre « je ne sais pas » quand les passages ne contiennent pas la réponse. |
| Zero-shot | Utiliser un modèle tel quel, sans l'entraîner ni lui montrer d'exemples de la tâche. |
| Few-shot | Donner au modèle quelques exemples de la tâche dans son entrée, sans l'entraîner. |
| Fine-tuning | Entraîner un modèle existant sur des données de la tâche pour l'y adapter. |
| NLI | *Natural Language Inference* : décider si une phrase en implique une autre, la contredit, ou ni l'un ni l'autre. |
| OCR | Reconnaissance de caractères : transformer l'image d'un texte scanné en texte. |

## Évaluation

| Terme | Définition en une ligne |
| --- | --- |
| Baseline | Système de référence volontairement simple, auquel on compare les améliorations. |
| Run | Une exécution complète de l'évaluation avec une configuration donnée ; ses résultats sont dans `experiments/`. |
| Trace | Enregistrement de ce que le système a fait pour chaque question (chunks récupérés, rangs, scores), base de l'analyse des échecs. |
| Jeu de test | Questions avec leurs réponses et articles attendus, qui servent à mesurer le système (`eval/questions.csv`). |
| Recall@k | Part des éléments pertinents (ici, les couples attendus) retrouvés parmi les k premiers résultats. |
| Hit@k | Vaut 1 si au moins un résultat pertinent figure parmi les k premiers, 0 sinon ; ne mesure pas la couverture partielle. |
| Couple attendu | Dans ce projet, un (texte, article) qu'une question doit retrouver ; c'est l'unité comptée par le recall@k et le MRR. |
| Fonction pure | Fonction dont le résultat ne dépend que de ses arguments, sans lire ni écrire ailleurs ; elle se teste sur des cas calculés à la main. |
| Injection de dépendance | Passer une fonction en argument (ici la recherche) au lieu de l'appeler en dur, pour la remplacer par une fausse dans les tests. |
| Recherche factice | Fausse fonction de recherche qui renvoie des chunks fabriqués à la main, pour tester l'évaluation sans index ni Ollama. |
| Empreinte (hash, SHA-256) | Suite de caractères calculée à partir du contenu d'un fichier : elle change dès qu'un octet change, ce qui prouve que deux runs ont lu les mêmes données. |
| Caractères partagés | Taille de l'intersection entre l'intervalle d'un chunk et celui d'un article du même texte ; mesure si un chunk « contient » vraiment l'article ou n'en touche que le bord. |
| Indulgences | Deux comptes de `metrics.json` qui montrent ce que le recall laisse passer : articles « trouvés » avec moins de 100 caractères partagés, places du top 10 prises par le préambule ou les annexes (D-014). |
| `git_dirty` | Indique si le code avait des modifications non commitées au moment du run ; un run qui sert à une décision doit avoir `false`. |
| Digest (d'un modèle) | Empreinte SHA-256 des fichiers d'un modèle, donnée par Ollama (`ollama list`, colonne ID) ; deux runs au même digest ont utilisé exactement les mêmes poids. |
| Normalisation L2 | Diviser un vecteur par sa longueur pour le ramener à une longueur 1 ; le produit scalaire de deux vecteurs normalisés est alors leur similarité cosinus. |
| Recherche exhaustive | Comparer la question à tous les vecteurs de l'index, sans structure d'approximation (HNSW, IVF) ; exacte, et assez rapide pour quelques centaines de chunks. |
| Tri stable | Tri qui garde l'ordre d'origine des éléments de même score ; les égalités donnent donc le même classement à chaque run. |
| Préfixe d'instruction | Phrase que certains modèles d'embedding (e5, bge v1.5) demandent devant la question (« query: … ») ; `bge-m3` n'en demande pas. |
| Test de mutation | Casser volontairement une ligne du code (par exemple retirer la normalisation) pour vérifier que le test échoue ; un test qui reste vert ne protège rien. |
| Rejouabilité | Propriété d'un run : relancé avec la même configuration et les mêmes données, il donne exactement les mêmes résultats. |
| Precision@k | Part des k premiers résultats qui sont pertinents. |
| MRR | *Mean Reciprocal Rank* : moyenne de 1/rang du premier résultat pertinent ; récompense un bon résultat placé tôt. |
| MAP | *Mean Average Precision* : moyenne de la précision à chaque rang où apparaît un résultat pertinent ; juge tout le classement. |
| nDCG | Score de classement qui donne plus de poids aux résultats pertinents placés en tête, normalisé entre 0 et 1. |
| Fidélité | La réponse s'appuie-t-elle uniquement sur les passages retrouvés, sans rien inventer ? |
| RePASs | Métrique de RIRAG : combine appui sur les passages, absence de contradiction et couverture des obligations (voir les notes de travail (non publiées)). |
| LCS (plus longue sous-suite commune) | Plus longue suite de mots qui apparaît dans les deux textes, dans le même ordre, mais pas forcément côte à côte. |
| ROUGE-L | Mesure de ressemblance entre deux textes fondée sur la LCS : F = 2 × LCS / (longueur 1 + longueur 2), de 0 (rien de commun) à 1 (mêmes mots, même ordre) ; calculée ici sur les mots, sans bibliothèque. |
| Quasi-doublon | Deux questions presque identiques ; ici, un ROUGE-L strictement supérieur à 0,7 (`NEAR_DUPLICATE_ROUGE_L`, D-042). Entre deux jeux, il signale une fuite possible du réglage vers le test. |
| Normalisation NFC | Écriture unique d'un caractère accentué (« é » en un seul caractère, pas « e » plus un accent) ; sans elle, deux mots identiques à l'œil peuvent différer pour l'ordinateur. |
| Bootstrap | Rééchantillonnage : on tire au hasard, avec remise, des questions du jeu, on recalcule le score sur ce tirage, et on recommence des milliers de fois pour voir de combien le score varie. |
| Intervalle de confiance (IC) | Fourchette qui contient la vraie valeur d'une mesure dans 95 % des cas (ici, entre les percentiles 2,5 et 97,5 des tirages du bootstrap) ; si elle exclut 0, l'écart n'est probablement pas dû au hasard. |
| Rang réciproque | 1 divisé par le rang du premier bon résultat d'une question (rang 1 : 1 ; rang 4 : 0,25 ; absent : 0) ; sa moyenne sur les questions est le MRR. |
| Graine (*seed*) | Nombre qui fixe le tirage au hasard : avec la même graine, on retrouve exactement les mêmes tirages, donc le même intervalle (`--seed`, 0 par défaut). |
| Test des signes exact bilatéral | Test qui ne compte que les questions gagnées et perdues entre deux runs (égalités écartées) et demande si ce partage est plausible à pile ou face ; « exact » : calculé sur la loi binomiale, sans approximation ; « bilatéral » : un écart dans un sens ou dans l'autre compte (D-043). |
| Valeur p | Probabilité d'observer un partage au moins aussi déséquilibré entre gagnées et perdues si les deux runs étaient équivalents ; plus elle est petite, moins le hasard l'explique (seuil : p < 0,05). |
| Quantification (Q4_K_M) | Stocker les poids d'un modèle sur moins de bits (ici environ 4 au lieu de 16) : modèle bien plus léger, réponses un peu moins précises. |
| Couple `texte:article` | Désignation d'un attendu au format de `eval/questions.csv` (ex. `LBC-01:3`) ; un passage le « couvre » s'il appartient au même texte et contient cet article. Accepté par `probe --expect` à côté de l'identifiant de disposition (`LBC-01:art-3`). |
| Test de caractérisation | Test écrit sur un comportement que le code a déjà : il passe dès l'écriture et sert à le figer contre une régression. |
| Juge extérieur | Ce qui montre qu'un résultat est juste sans dépendre de celui qui l'a produit : un test, une mesure, ou une personne qui n'a pas construit le système. |
| Biais de vocabulaire | Des questions écrites par quelqu'un qui vient de lire l'article reprennent ses mots, ce qui avantage la recherche par rapport aux questions de vrais utilisateurs. |
| Fiche du jeu (*dataset card*) | Document publié avec un jeu de données : origine, méthode de construction, licence, limites, modifications apportées aux sources. |
| Tableau des résultats (*leaderboard*) | Page publique qui classe les systèmes évalués sur un même benchmark, ouverte aux soumissions extérieures. |
| Preuve de concept (*POC*) | Prototype limité qui montre qu'une solution est faisable avant d'investir dans sa version complète. |
| Workshop | Petite conférence thématique, souvent rattachée à une grande (ex. NLLP avec EMNLP), où l'on publie des articles courts relus par des pairs. |

## Architecture

| Terme | Définition en une ligne |
| --- | --- |
| Seuil de refus | Score sous lequel le meilleur candidat est jugé trop faible : l'assistant refuse au lieu d'appeler le LLM. |
| Nettoyage de pages | Retrait de lignes parasites (numéros de page seuls, papier à en-tête) du texte des pages avant le découpage, sans modifier `pages.jsonl` ; activé par `--cleaning`. |
| Empreinte des règles (`cleaning_sha`) | Empreinte sha256 de `src/ingest/cleaning.py` enregistrée dans l'index nettoyé ; le run refuse un index dont l'empreinte diffère du code, pour que chunks et intervalles du score restent alignés. |
| Contrat (entre blocs) | Ce qu'un bloc du pipeline reçoit et rend (champs, types, garanties) ; tant qu'il tient, on peut changer l'intérieur du bloc sans toucher aux autres. |
| Unité citable | Le plus petit passage que l'assistant cite (article, alinéa, définition), avec un identifiant stable ; distincte du chunk, qui est l'unité de recherche. |
| Identifiant structurel | Identifiant construit à partir de la place du passage dans le texte (`LBC-01:art-2:def-12`) plutôt que d'un numéro d'ordre ; il survit à un changement de découpage. |
| Registre des textes | La table qui fait foi sur chaque texte (statut, remplacé par, dates) ; ici `corpus/inventaire.csv`, lue au moment de la requête. |
| Enveloppe de réponse | L'objet commun rendu par chaque module (textes, chiffres, routeur) : réponse, affirmations, sources, refus, vérification. |
| Marqueur de citation | Numéro entre crochets (`[1]`, `[2][3]`, `[1, 2]`) que le LLM met en fin de phrase pour désigner le passage numéroté du prompt qui l'appuie. |
| Affirmation | Une phrase de la réponse, avec la liste des `unit_id` qu'elle cite ; c'est l'unité que la vérification contrôle. |
| Citation valide / invalide | Valide : le passage cité faisait partie de ceux donnés au LLM et il est citable. Invalide : « hors contexte » (numéro sans passage) ou « non citable » (préambule, visas). |
| `trace_id` (UUID) | Identifiant aléatoire (UUID version 4) de chaque réponse, repris dans l'enveloppe et dans la trace, pour retrouver un appel et y rattacher un retour. |
| Sortie structurée | Réponse d'un LLM dans un format imposé (souvent JSON) que le code peut lire sans ambiguïté. |
| Schéma versionné | Format de données qui porte son numéro de version, pour relire les anciens enregistrements quand le format évolue. |
| P95 | La durée sous laquelle tombent 95 % des requêtes ; plus parlant que la moyenne pour la lenteur ressentie. |

## Questions en chiffres (phase 4)

| Terme | Définition en une ligne |
| --- | --- |
| NL2SQL (question vers SQL) | Transformer une question en français en une requête SQL, le langage qui interroge une base de données. |
| SQLite | Base de données contenue dans un seul fichier, lue sans serveur. |
| Contrôleur d'accès (`set_authorizer`) | Fonction que SQLite appelle avant chaque lecture ou action d'une requête : elle répond « permis » ou « interdit ». |
| Liste blanche | Liste de ce qui est permis ; tout le reste est refusé, y compris ce qu'on n'a pas prévu. |
| Arbre syntaxique | Une requête découpée en éléments emboîtés (colonnes, filtres, calculs), ce qui permet de la vérifier sans se fier au texte. |
| CTE (`WITH … AS`) | Table temporaire nommée au début d'une requête ; peut cacher une vraie table si elle porte le même nom. |
| Contrôle par les données | Le code relit lui-même, sans le modèle, les valeurs que la question désigne, puis exige que chaque nombre de la réponse en vienne (D-056). |
| Manifeste | Registre des fichiers téléchargés : adresse, date, taille et empreinte de chacun. |
| Écriture atomique | Écrire à côté, puis renommer : un arrêt au milieu ne laisse jamais un fichier à moitié écrit. |
| Format long | Une ligne par valeur (indicateur, pays, période), au lieu d'une colonne par année. |
| Aller-retour | Vérifier que la question écrite par le code est relue à l'identique par ce même code. |
| Échappement HTML | Neutraliser les signes `<`, `>` et `&` d'une donnée pour qu'elle reste du texte dans une page web. |
| Routeur | Code qui choisit quel module répond à une question : textes, chiffres, les deux ou aucun. |
| Matrice de confusion | Tableau qui croise la réponse attendue (en ligne) et la réponse donnée (en colonne) : les erreurs sont hors de la diagonale. |
| Lot de réglage, lot de contrôle | Le premier sert à écrire les règles ; le second, écrit sans les connaître, sert une seule fois à les vérifier. |
| Repli | Méthode de secours quand la principale n'est pas disponible. |
| Glissement annuel | Variation d'un mois par rapport au même mois de l'année précédente ; à distinguer de la moyenne annuelle. |
| Point de pourcentage | Écart entre deux pourcentages : passer de 2 % à 5 %, c'est 3 points, pas 3 %. |
| Aplatissement de requête | SQLite fusionne une CTE ou une sous-requête dans la requête qui l'utilise, en recopiant ses expressions à chaque usage ; ce coût est payé avant l'exécution. |
| Défense en profondeur | Plusieurs contrôles indépendants, chacun testé seul : si l'un laisse passer, un autre arrête. |

## Mesure d'un juge (phase 3)

| Terme | Définition en une ligne |
| --- | --- |
| Relecture en aveugle | L'humain juge sans voir le verdict du modèle juge, pour ne pas être influencé. |
| Faux signal | Cas signalé comme échec par un contrôle automatique, et qui n'en est pas un à la lecture. |

## Interface locale (phase 6)

| Terme | Définition en une ligne |
| --- | --- |
| Politique de contenu (CSP) | En-tête par lequel le serveur dit au navigateur ce que la page a le droit d'exécuter et de charger ; tout le reste est bloqué. |
| Contrôle de `Host` et `Origin` | Le serveur vérifie à qui la demande est adressée et de quelle page elle vient, pour qu'un autre site ouvert dans le navigateur ne puisse pas l'interroger. |
| Adresse de boucle (`127.0.0.1`) | Adresse qui désigne le poste lui-même : un serveur qui n'écoute qu'elle est invisible du réseau. |
| Verrou non bloquant | Jeton qu'une seule demande peut tenir ; les autres apprennent aussitôt qu'il est pris, au lieu d'attendre. |

## Statistiques, second lot (phase 4)

| Terme | Définition en une ligne |
| --- | --- |
| Position extérieure globale | Ce qu'un pays possède à l'étranger moins ce qu'il doit à l'étranger, à une date donnée. |
| Centrale des risques | Registre où les banques déclarent leurs crédits importants, tenu par la banque centrale. |
| TOFE | Tableau des opérations financières de l'État : recettes, dépenses, solde et financement. |
| Convention de signe | Règle de la source qui dit si un flux sortant s'écrit en plus ou en moins. |
| Sonde | Question fabriquée par un programme pour vérifier qu'une réponse ne bascule pas vers une autre série. |
