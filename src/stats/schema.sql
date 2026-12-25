-- Base complète bceao.sqlite (D-055). Jamais ouverte par une requête du LLM.
CREATE TABLE pays (code TEXT PRIMARY KEY, nom TEXT NOT NULL, est_union INTEGER NOT NULL);
CREATE TABLE tableau (
    id INTEGER PRIMARY KEY, code TEXT NOT NULL, titre TEXT NOT NULL, frequence TEXT NOT NULL,
    url TEXT NOT NULL, date_extraction TEXT NOT NULL, sha256 TEXT NOT NULL
);
CREATE TABLE indicateur (
    code TEXT PRIMARY KEY, libelle TEXT NOT NULL, libelle_complet TEXT NOT NULL, unite TEXT NOT NULL,
    magnitude TEXT NOT NULL, unite_affichee TEXT NOT NULL, source TEXT NOT NULL, type_serie TEXT NOT NULL, methode TEXT NOT NULL
);
CREATE TABLE indicateur_tableau (
    indicateur TEXT NOT NULL REFERENCES indicateur, tableau INTEGER NOT NULL REFERENCES tableau,
    rang INTEGER NOT NULL, PRIMARY KEY (indicateur, tableau)
);
CREATE TABLE observation (
    indicateur TEXT NOT NULL REFERENCES indicateur, pays TEXT NOT NULL REFERENCES pays,
    annee INTEGER NOT NULL, mois INTEGER NOT NULL, valeur REAL NOT NULL,
    motif TEXT, -- renseigné : valeur exclue de stats (D-057)
    PRIMARY KEY (indicateur, pays, annee, mois)
);
