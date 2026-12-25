# Contexte du projet

## En une phrase

Construire un assistant qui répond aux questions sur la réglementation de l'UMOA en citant l'article exact, puis qui répond aussi aux questions chiffrées à partir des statistiques de la BCEAO.

## Pourquoi ce projet

- **Un cas vérifiable.** Un assistant construit sur les textes publics de la BCEAO, qui cite l'article exact à chaque réponse, se juge sur pièces : chacun peut ouvrir la source citée et contrôler.
- **Du texte aux chiffres.** Le projet réunit deux besoins courants des équipes de contrôle financier : retrouver une règle dans un texte, et interroger des statistiques en langage naturel (NL2SQL), ici dans le contexte d'une banque centrale.
- **Méthode.** Le RAG sur des textes juridiques (découpage structurel, recherche hybride, citations, évaluation) et l'orchestration agentique se transposent bien au-delà de la BCEAO.

## Pourquoi c'est crédible côté BCEAO

- La BCEAO a lancé une réflexion sur l'IA (comité dédié en 2024, conférence en 2025) mais en est encore aux premiers usages.
- D'autres banques centrales l'ont déjà fait : la BCE utilise Athena pour analyser des millions de documents de supervision, et a testé un outil qui traduit des questions en langage courant en requêtes sur ses données. Ce projet combine ces deux idées à l'échelle de l'UMOA.
- La souveraineté des données compte pour une banque centrale : le projet privilégie des modèles open-source exécutables en local.

## Périmètre

**Dans le périmètre**

- V1 : RAG sur les textes réglementaires publics (Recueil des textes légaux et réglementaires de la BCEAO, instructions et circulaires de la Commission Bancaire).
- V2 : NL2SQL sur des statistiques publiques de la BCEAO.
- V3 : un routeur qui décide si une question porte sur les textes, les chiffres ou les deux.

**Hors périmètre (pour l'instant)**

- Conseil juridique : l'assistant cite les textes, il ne remplace pas un juriste.
- Les textes CEDEAO, sauf quand ils recoupent un sujet UEMOA.
- Les données non publiques, de quelque source que ce soit.
- La détection de fraude sur les paiements (piste écartée pour ce projet, possible plus tard).

## Contraintes

- **Données** : uniquement publiques. Les PDF se téléchargent à la main depuis bceao.int et cb-umoa.org.
- **Langue** : français.
- **Souveraineté** : modèles open-source, exécutables en local.
- **Temps** : projet mené à temps partiel.
