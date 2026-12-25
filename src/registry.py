"""Registre des textes : `corpus/inventaire.csv`, seule source du statut (D-016).

Le registre est lu au moment de la requête ; il ne lit aucun index. Les dates sont rendues
telles quelles, en texte (certaines portent une remarque).
"""
import csv
import hashlib
import io
import unicodedata
from pathlib import Path

STATUSES = ("en vigueur", "abrogé", "modifié")
MANDATORY_COLUMNS = ("id", "statut", "remplace_par")


class RegistryError(ValueError):
    """Inventaire incohérent ; le message nomme la ligne et le champ fautifs."""


class Registry:
    """Les textes de l'inventaire, par `texte_id`, et l'empreinte du fichier."""

    def __init__(self, texts: dict[str, dict], sha256: str):
        self._texts = texts
        self.sha256 = sha256

    def ids(self) -> list[str]:
        """Identifiants des textes, dans l'ordre du fichier."""
        return list(self._texts)

    def __getitem__(self, texte_id: str) -> dict:
        try:
            return self._texts[texte_id]
        except KeyError:
            raise KeyError(f"texte « {texte_id} » absent du registre (corpus/inventaire.csv)") from None


def load_registry(path) -> Registry:
    """Lit l'inventaire `path` et rend le registre.

    Les lignes sont numérotées comme dans un éditeur (l'en-tête est la ligne 1). Les valeurs
    `id`, `statut` et `remplace_par` sont normalisées en NFC avant les contrôles. Un fichier
    non UTF-8, une colonne obligatoire absente ou un inventaire vide lèvent `RegistryError`.
    """
    raw = Path(path).read_bytes()
    try:
        content = raw.decode("utf-8-sig")  # tolère le BOM d'un export Excel
    except UnicodeDecodeError as error:
        raise RegistryError(f"fichier non lisible : l'inventaire doit être en UTF-8 ({error})") from error
    reader = csv.DictReader(io.StringIO(content, newline=""))
    for column in MANDATORY_COLUMNS:
        if column not in (reader.fieldnames or []):
            raise RegistryError(f"ligne 1, champ « {column} » absent de l'en-tête")
    texts: dict[str, dict] = {}
    lines: dict[str, int] = {}
    for row in reader:
        # `line_num` est la dernière ligne lue ; on retranche les retours à la ligne internes
        # des champs entre guillemets. Les lignes vides, sautées par le lecteur, ne décalent rien.
        line = reader.line_num - sum(v.count("\n") for v in row.values() if isinstance(v, str))
        for column in MANDATORY_COLUMNS:
            row[column] = unicodedata.normalize("NFC", row[column] or "")
        if row["id"] in texts:
            raise RegistryError(f"ligne {line}, champ « id » : {row['id']!r} est en double")
        if row["statut"] not in STATUSES:
            raise RegistryError(
                f"ligne {line}, champ « statut » : {row['statut']!r} "
                f"n'est pas parmi {', '.join(STATUSES)}"
            )
        texts[row["id"]] = row
        lines[row["id"]] = line
    if not texts:
        raise RegistryError("aucun texte dans l'inventaire")
    for texte_id, row in texts.items():
        if row["remplace_par"] == texte_id:
            raise RegistryError(
                f"ligne {lines[texte_id]}, champ « remplace_par » : {texte_id!r} "
                "ne peut pas se remplacer lui-même"
            )
        if row["remplace_par"] and row["remplace_par"] not in texts:
            raise RegistryError(
                f"ligne {lines[texte_id]}, champ « remplace_par » : {row['remplace_par']!r} "
                "n'est pas un texte de l'inventaire"
            )
    return Registry(texts, hashlib.sha256(raw).hexdigest())


def load_registry_or_exit(path) -> Registry:
    """Comme `load_registry`, mais un inventaire incohérent arrête le programme avec son message."""
    try:
        return load_registry(path)
    except RegistryError as error:
        raise SystemExit(str(error)) from error
