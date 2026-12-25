# Essai du 25 décembre 2026, module des chiffres : pas un résultat

- **Quoi** : 4 questions de réglage (S001, S006, S010, S015), `qwen2.5:3b` en local, une seule fois. Aucune prédiction n'a été demandée avant (règle 8) : ce compte ne sert à rien décider.
- **Vu** : 2 exactes, 2 refus à tort, 0 chiffre faux. Durée totale : 48 s, chargement du modèle compris.
- **Cause des 2 refus** : le modèle invente `code='N1'` et met le vrai code dans la colonne `indicateur`. La garde l'arrête deux fois de suite, nouvel essai compris. La consigne est revue au ticket 09.
- **Sans modèle**, les mêmes questions passent : sur une question que le code sait lire, le modèle n'apporte rien aujourd'hui. À trancher sur un vrai jeu de questions.
