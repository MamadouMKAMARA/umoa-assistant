# Roadmap

Les durées sont indicatives (projet mené à temps partiel). On ne passe à la phase suivante que si le **critère de passage** est atteint : c'est l'évaluation qui décide, pas le calendrier.

| Phase | Objectif | Durée indicative | Critère de passage |
| --- | --- | --- | --- |
| 0. Corpus et jeu de test | Comprendre la structure des textes, constituer l'inventaire et les premières questions | 1 à 2 semaines | 3 textes analysés ; 30 questions avec article attendu |
| 1. Baseline naïve | Obtenir un premier score de référence | 2 à 3 jours | Pipeline de bout en bout qui tourne ; recall@k mesuré ; atelier « architecture cible » tenu |
| 2. V1 RAG structurel | Découpage par article, recherche hybride, reranker, citations | 2 à 3 semaines | Gain net sur le recall@k par rapport à la baseline ; citations vérifiées |
| 3. Évaluation approfondie | Étendre le jeu de test, analyser les échecs, décider des suites | 2 à 3 semaines à temps partiel (estimation du 18 décembre 2026 ; 1 semaine prévue au départ) | 60 à 100 questions ; liste des types d'échec ; décision GraphRAG oui/non |
| 4. NL2SQL statistiques | Base de données à partir des stats BCEAO, requêtes en langage naturel | 2 semaines | 20 questions chiffrées avec réponse exacte vérifiée |
| 5. Routeur agentique | Une seule interface qui choisit textes, chiffres ou les deux | 1 à 2 semaines | Routage correct sur un jeu de questions mixtes |
| 6. Démo et valorisation | Démo publique, README de qualité, note de présentation du projet | 1 semaine | Démo en ligne ou vidéo ; note de 2 pages |

## Prochaines étapes

État au 25 décembre 2026. Le projet est publié **avant** une relecture approfondie des réponses : l'auteur en a relu une partie, sans méthode fixée d'avance. C'est un choix, et voici ce qui reste à faire, dans l'ordre.

| # | Étape | Pourquoi | Terminé quand |
| --- | --- | --- | --- |
| 1 | **Relire les réponses en profondeur** | Les 17 réponses justes sur 28 ont été comptées par un agent d'IA | L'auteur a jugé les 30 réponses du modèle 14B ; l'accord avec l'agent est publié |
| 2 | **Construire la base de questions et réponses** | 30 questions, toutes utilisées pour régler, c'est trop peu | 60 questions neuves, relues et figées avant toute mesure |
| 3 | **Améliorer l'exactitude** | Un article nécessaire manque souvent dans les 5 passages donnés au modèle | Réglages faits sur les 30 premières questions seulement, règle d'acceptation écrite avant chaque essai |
| 4 | **Mesurer une seule fois** | Savoir si les gains tiennent sur des questions nouvelles | Ancienne et nouvelle versions comparées sur les 60 questions, résultat publié même s'il est décevant |
| 5 | **Faire auditer** | L'auteur n'est pas juriste | Un relecteur en droit ou en conformité a relu au moins 20 questions et leurs réponses |
| 6 | **Mesurer les chiffres et le routeur** | Leurs questions de contrôle ont servi à les corriger | 30 questions neuves de chiffres et un nouveau lot de routage |
| 7 | **Refaire l'interface et filmer la démo** | La page actuelle est fonctionnelle, pas finie | Vidéo courte, chaque scène rejouée sans montage trompeur |

Les questions neuves ne seront pas publiées avant l'étape 4.

**À long terme : les textes de la CEDEAO** (Communauté économique des États de l'Afrique de l'Ouest). Un même sujet peut être couvert par la CEDEAO, l'UEMOA et la BCEAO : l'assistant devra citer chaque texte et dire lequel s'applique. À commencer seulement quand l'exactitude est mesurée sur les textes actuels.
