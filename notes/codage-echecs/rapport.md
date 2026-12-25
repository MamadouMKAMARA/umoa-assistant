# Pourquoi l'assistant échoue, et ce que cela dit d'un graphe

23 décembre 2026. Classement des 30 questions de réglage à partir des runs déjà enregistrés. Aucun modèle lancé.

**En bref.** La recherche perd au moins un article sur 9 questions sur 28, et le 14B (`qwen2.5:14b`) donne une réponse insuffisante sur 11 questions sur 28. Dans 8 de ces 11 cas, un article nécessaire n'était pas dans les 5 passages fournis : la recherche est le premier problème. Un renvoi non suivi explique 2 ou 3 échecs de recherche sur 9 (22 à 33 %), et jusqu'à 3 sur 6 (50 %) sans les questions douteuses : le seuil d'un tiers de D-040 est atteint ou non selon la lecture. Avec les 5 passages fournis aujourd'hui, ajouter les articles cités ne ramènerait l'article manquant que pour une question, Q008. **Rien ici ne justifie de construire un GraphRAG maintenant**, mais 9 échecs ne suffisent pas à fermer la question.

Vocabulaire : le *recall@10* est la part des articles attendus trouvés dans les 10 premiers résultats ; un *renvoi* est une phrase comme « visé à l'article 48 » ; un *GraphRAG* cherche dans un graphe d'entités et de relations extrait des textes par un modèle de langue. Règles de codage : [`grille.md`](grille.md), commitée avant la lecture des réponses. Preuves : [`feuille.csv`](feuille.csv).

## 1. Statut

Pré-codage sur le jeu de réglage. Les tickets 16 et 19 demandent 90 questions et restent ouverts ; D-036 écarte une décision d'architecture sur ces 30 questions. Les seuils de D-040 et de D-028 sont donc **indicatifs**. Personne de compétent en droit n'a relu : la justesse sur le fond est à confirmer.

## 2. Les causes

### Recherche : 9 échecs sur 28 (run `nettoyage`, un attendu hors des 10 premiers)

| Cause principale | Nombre | Questions | Piste |
| --- | --- | --- | --- |
| Trouvé mais trop bas (rangs 11 à 50) | 4 | Q005, Q009, Q012, Q028 | Reclassement, vocabulaire |
| Renvoi non suivi (sens strict) | 2 | Q008, Q026 | Ajout des articles cités |
| Attendu douteux | 2 | Q004, Q021 | Corriger le jeu |
| Plusieurs textes à combiner | 1 | Q027 | Recherche par texte (ticket 17) |
| Mauvaise version ; article absent ou mal extrait | 0 | | |

Ce tableau est celui du premier codage. À la lettre de la grille, Q028 passe en « renvoi non suivi » (sections 3 et 7).

Trois faits traversent ces catégories :

- **Le vocabulaire** pèse dans 4 cas : « agence immobilière » et EPNFD (entreprises et professions non financières désignées) pour Q009, « haute direction » et « organe exécutif » pour Q012, « ministre » et personne politiquement exposée pour Q027, « cryptomonnaies » et actifs virtuels pour Q028.
- **Les préambules** occupent 5 des 10 premières places de Q028 et 4 de Q005, alors qu'ils ne peuvent pas être cités.
- **Une lecture abîmée** : dans LBC-03, art. 3, « Fintech » est lu « Finîech ». L'article est au rang 7 pour Q021. L'effet sur le classement n'est pas mesuré.

### Réponse du 14B : 17 justes, 11 insuffisantes sur 28

| Verdict | Nombre | Questions |
| --- | --- | --- |
| Juste | 17 | |
| Incomplète | 4 | Q004, Q008, Q012, Q026 |
| Fausse | 3 | Q003 (en partie), Q009, Q027 |
| Refus enregistré | 2 | Q005, Q028 |
| Refus caché : « Je ne sais pas » compté comme réponse | 2 | Q021, Q023 |

| Première étape en cause | Nombre | Questions |
| --- | --- | --- |
| Un article nécessaire manque dans les 5 passages | 8 | Q004 (attendu douteux), Q005, Q009, Q012, Q021, Q026, Q027, Q028 |
| Bon passage fourni, mal lu | 2 | Q003, Q008 (cas limites) |
| Bon passage fourni, refus | 1 | Q023 |

Sans les 3 attendus douteux : 8 réponses insuffisantes sur 25, dont 5 par article manquant.

Sur 4 refus à tort, un seul est une faute du modèle : **Q023**. LBC-05, art. 15 est son deuxième passage et nomme l'instruction de 2007. Pour Q005 et Q021, le modèle dit vrai : l'information n'est pas dans ce qu'il a reçu. Q028 répond « Oui » mais cite un préambule, donc la vérification la rejette. Les deux questions hors corpus (Q025, Q030) sont bien refusées.

Citations : aucune réponse n'a la mauvaise citation pour seul défaut. Q001 et Q003 ajoutent un second article qui parle d'un seuil sans en donner le montant.

### Refus cachés dans les autres runs

| Run | Refus à tort enregistrés | Refus cachés | Total à la lecture |
| --- | --- | --- | --- |
| 3B, marqueurs (machine à GPU) | 11 | 3 (Q005, Q010, Q018) | 14 |
| 3B, JSON | 3 | 0 | 3 |
| 3B, décodage contraint | 2 | 0 | 2 |
| 14B, marqueurs | 2 | 2 (Q021, Q023) | 4 |
| 3B, Mac (`reponse`, non comparable) | 10 | 4 (Q005, Q009, Q018, Q029) | 14 |

- La sous-estimation touche le format à marqueurs, pas le JSON.
- Trois réponses du 3B sur une machine à GPU (Q002, Q014, Q029) commencent par « Je ne sais pas » puis donnent l'information : elles ne sont pas comptées.
- L'avantage du 14B sur le 3B à marqueurs tient : 14 contre 4, 10 questions gagnées et aucune perdue (p = 0,002 au test des signes). D-050 n'est pas remise en cause, mais sa phrase « le 14B refuse aussi peu » que le JSON (2 contre 2) devient 4 contre 2.
- `metrics.json` signale déjà ces cas à part, sous `reponses_mixtes`, sans les compter comme refus.

## 3. Les renvois

**Dans les textes** : 127 articles sur 291 (44 %) en citent au moins un autre du corpus, soit 363 liens distincts. 108 citent leur propre texte et 23 un autre texte. Sur 25 mentions tirées au hasard, les 25 sont bien résolues ; une erreur est connue ailleurs (LBC-02, art. 7 : deux articles de la Loi uniforme cités sans la nommer sont manqués). Les renvois sans numéro (« l'article précédent ») et les liens par terme défini ne sont pas comptés. Ce contrôle porte sur les renvois détectés, pas sur ceux qui seraient manqués : 127 est sans doute un minimum.

**Dans les questions** : 5 sur 28 font intervenir un renvoi, soit entre deux articles attendus (Q008, Q010, Q020, Q026), soit dans l'énoncé (Q005). Q010 et Q020 réussissent sans qu'on le suive ; 3 sur 28 en ont donc besoin au plus.

| Question | Lien | L'ajout des articles cités aurait-il suffi ? |
| --- | --- | --- |
| Q008 | LBC-02, art. 8 (rang 3) cite LBC-01, art. 72 (rang 24) | **Oui pour la recherche**, avec 5 passages. La réponse n'y gagnerait sans doute rien : son défaut, oublier la CENTIF, vient d'un passage déjà fourni |
| Q026 | LBC-04, art. 12 (rang 6) cite les articles 5 et 6 | **Oui avec 10 passages, non avec 5.** L'article 12 porte sur le bénéficiaire effectif, le lien est donc un peu fortuit |
| Q005 | LBC-02, art. 8 cite l'article 72, et non l'inverse | **Non.** Il faudrait suivre deux liens, dont un à l'envers, et ajouter 47 articles |
| Q027 | LBC-01, art. 29 cite l'article 20 (rang 10) | **Non.** Même en sens inverse, il manquerait encore LBC-03, art. 5. (Question hors des 5 ci-dessus : le lien est dû au classement, pas à la question) |

**Règle de D-040, à titre indicatif** :

| Compte | Les 9 échecs | Sans les 3 attendus douteux (Q004, Q012, Q021) |
| --- | --- | --- |
| Sens strict, premier codage | 2 sur 9 (22 %) | 2 sur 6 (33 %) |
| Sens strict, à la lettre de la grille (Q028 en plus, relevé par le recodage) | 3 sur 9 (33 %) | 3 sur 6 (50 %) |
| Sens large (lien dans n'importe quel sens, ou numéro nommé dans la question), avec Q028 | 5 sur 9 (56 %) | 5 sur 6 (83 %) |

- Première condition (au moins un tiers) : **atteinte ou non selon la lecture**, de 22 % à 50 % au sens strict. Mais le préambule de LBC-02, rang 3 pour Q028, cite l'article 2 de la Loi uniforme, qui est attendu : à la lettre de la grille, c'est un troisième renvoi, et le tiers est atteint tout juste. Mon script ignore les préambules parce qu'ils ne peuvent pas être cités. Suivre ce lien n'aurait pas suffi : il mène à un article de plusieurs dizaines de définitions, et les articles 3 et 58 manqueraient toujours.
- Ce que le compte cache : quelle que soit la lecture, l'ajout des articles cités ne complète les passages que pour Q008 (5 passages) et Q026 (10 passages).
- Seconde condition (la recherche lexicale ne corrige pas) : le run `hybride` retrouve Q008 (rang 10), pas Q026. Ce run fusionne une recherche par mots, il ne cherche pas spécialement les numéros d'article. L'essai demandé par le ticket 19 reste à faire.
- Parsing (D-028, seuil de 15 %) : 0 échec sur 9 en cause principale, 1 suspect (Q021, 11 %). Non atteint.

## 4. Quatre méthodes, pour ces échecs de renvoi seulement

« Au mieux » compte les 4 échecs au sens large (Q005, Q008, Q026, Q027). C'est un plafond, pas un gain prévu. Q028 n'y est pas : son seul lien part d'un préambule et ne ramène ni l'article 3 ni l'article 58. Avec 5 passages, aucune réponse insuffisante ne serait corrigée de façon prévisible par l'ajout des articles cités.

| Méthode | Au mieux | Coût | Questions nécessaires (*) |
| --- | --- | --- | --- |
| **Ajout des articles cités** par les passages trouvés | 1 avec 5 passages (Q008) ; 2 avec 10 (Q026 aussi) | Aucun modèle. 3 articles de plus en médiane, 11 au plus avec 5 passages (environ 1 040 caractères par article) ; jusqu'à 56 avec 10 passages, car LBC-01, art. 197 en cite 52 | 220 (1 gain sur 28) ; 110 (2 sur 28) |
| **Graphe léger de D-040** | Identique : même table, préparée d'avance. Étendu aux deux sens et à deux sauts, il ajoute Q005 | Table déjà extraite par motifs ici. L'extension ajoute 66 articles en médiane : trop pour le modèle sans tri | Comme ci-dessus ; 73 pour 3 sur 28 |
| **Recherche en plusieurs étapes** | 4, si le modèle formule bien la seconde recherche : non vérifiable sur les traces | Au moins un appel de plus au modèle : environ 2 s avec le 14B sur une machine à GPU, 25 s avec le 3B sur le Mac (médianes d'une réponse). D-035 demande d'essayer d'abord la recherche par texte | 54 (4 sur 28) |
| **GraphRAG complet** | 4 en théorie, sans preuve | Le modèle lit les 440 morceaux (environ 336 000 caractères), extrait et fusionne des entités, à refaire si un texte change. Il peut inventer des liens (règle 1 du projet), à contrôler à la main | 54 au mieux |

(*) Pour avoir 80 % de chances d'une différence démontrée selon D-043, en supposant **aucune question perdue** et la même proportion de gains que dans ce jeu. D-043 exige au moins 6 questions gagnées et 0 perdue. Avec les 10 questions `renvoi` prévues, il faudrait en gagner 6.

**Une piste existe déjà, sans graphe.** Le reclassement par un second modèle (*reranker*), dont le run est enregistré, remonte dans les 5 premiers l'article manquant de Q005 (rang 5), Q008 (rang 3), Q012 (rang 1) et Q021 (LBC-03, art. 3, rang 1). Il ne corrige ni Q026 ni Q027, et il a été refusé parce qu'il perd Q020 et Q023 (D-019). Le ticket 18 prévoit de le rejuger sans les préambules.

**Grille du skill `rag-architect`** (il faut 4 oui sur 6), lecture de l'agent : échecs factuels répétés, oui ; besoin de réponses ancrées et exactes, oui ; valeur portée par les relations, en partie (44 % des articles en citent un autre, 2 échecs sur 9) ; ontologie réutilisable, non trouvée dans le projet ; entretien à long terme, non ; bénéfice clair, non démontré. Soit 2 ou 3 sur 6.

## 5. Ce que les données permettent de dire

- **Oui** : sur ce jeu, la plupart des mauvaises réponses commencent par une recherche incomplète, et les renvois n'en sont pas la première cause.
- **Non** : qu'une méthode serait meilleure qu'une autre, ni que les renvois compteraient peu sur d'autres questions. Le jeu n'a qu'une question de type `renvoi`.
- Le recall@10 de 0,807 est légèrement flatteur : Q012 compte LBC-03, art. 2 comme trouvé grâce à la définition de « Banque », alors que la réponse demande celle de l'organe exécutif. Corrigé pour cette seule question, il serait de 0,789.
- Les rangs viennent du Mac et les réponses de la machine à GPU. Les 5 passages sont les mêmes, dans le même ordre, pour les 30 questions.

## 6. Attendus douteux, à trancher par Mamadou (`eval/questions.csv` n'est pas modifié)

| Question | Doute |
| --- | --- |
| Q004 | LBC-02, art. 2 applique le point 26 h) de la Loi uniforme, « les autres personnes ». Le commerce de métaux précieux est au point 26 c), sans seuil : les 5 millions ne viseraient pas le bijoutier. À confirmer par un juriste |
| Q021 | L'ancien texte (LBC-05, art. 3) est attendu alors que la question ne le demande pas (guide, section 4) |
| Q012 | LBC-01, art. 29 (« haute direction »), au rang 2, répond aussi ; il n'est pas dans les attendus |

## 7. Accord du recodage

Un relecteur automatique a recodé 16 questions sans voir le premier codage : les 11 qui ont un échec, et 5 réussites tirées au hasard. **Ce n'est pas un second lecteur humain** : deux agents peuvent partager les mêmes erreurs. Il avait lu `AGENTS.md`, chargé d'office, qui mentionne Q023.

| Élément | Accord | Désaccords |
| --- | --- | --- |
| Cause principale en recherche | 15 sur 16 (8 sur 9 échecs) | Q028 : `RENVOI` à la lettre, contre `TROP-BAS`. Il juge lui-même ce renvoi « le plus fragile » et dirait `TROP-BAS` sur le fond |
| Verdict de la réponse | 16 sur 16 | |
| Cause de la réponse insuffisante | 11 sur 11 | |
| Doute sur l'attendu | 14 sur 16 | Q006 (la même définition existe dans LBC-04) et Q028 (l'article 58 n'est pas demandé) |

Le premier codage n'a pas été modifié après coup. Cas limites signalés des deux côtés : Q003 et Q008, qui passeraient en « juste » avec une lecture plus souple (19 justes au lieu de 17).

## 8. Jeu public

Voir `jeu-public.md`.
