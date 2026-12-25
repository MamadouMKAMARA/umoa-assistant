"""Du mot courant au terme de la loi : la question est complétée avant la recherche dans les textes.

La table `corpus/vocabulaire.csv` va dans un seul sens (« bijoutier » -> « Entreprises et Professions
Non Financières Désignées ») et chaque ligne nomme la disposition qui la justifie. Seule la recherche
reçoit la question complétée : le modèle de réponse garde celle de l'utilisateur.
"""
import csv
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
VOCABULARY_PATH = ROOT / "corpus" / "vocabulaire.csv"
COLUMNS = ("mot_courant", "terme_legal", "source", "preuve", "nature", "sauf")
NATURES = ("loi", "usage")  # la preuve est dans la définition / équivalence courante choisie par l'auteur


def normalize(text: str) -> str:
    """Mots séparés par une espace : minuscules, sans accents ni ponctuation ; « s » et « x » finaux retirés."""
    text = unicodedata.normalize("NFKD", text.lower().replace("œ", "oe"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"(?<=\w{2})[sx]$", "", word) for word in re.findall(r"[a-z0-9]+", text))


@dataclass(frozen=True)
class Entry:
    word: str  # normalisé
    term: str  # tel qu'écrit dans la loi
    source: str
    proof: str
    exceptions: tuple[str, ...]  # expressions normalisées où le mot ne compte pas


class Vocabulary:
    def __init__(self, entries: list[Entry], sha256: str):
        self.entries = entries
        self.sha256 = sha256

    def terms(self, question: str) -> list[str]:
        """Les termes de la loi à ajouter, sans doublon, dans l'ordre de la table."""
        asked = f" {normalize(question)} "
        found = []
        for entry in self.entries:
            text = asked
            for exception in entry.exceptions:
                text = text.replace(f" {exception} ", " | ")
            if f" {entry.word} " in text and f" {normalize(entry.term)} " not in asked and entry.term not in found:
                found.append(entry.term)
        return found

    def expand(self, question: str) -> str:
        """« question (terme ; terme) » ; la question inchangée si aucun mot de la table n'y est."""
        terms = self.terms(question)
        return f"{question} ({' ; '.join(terms)})" if terms else question

    def wrap(self, search):
        """La même recherche, qui reçoit la question complétée."""
        return lambda question, k: search(self.expand(question), k)


def load_vocabulary(path=VOCABULARY_PATH) -> Vocabulary:
    """Lit la table ; une ligne incomplète, en double ou d'une nature inconnue lève `ValueError`."""
    raw = Path(path).read_bytes()
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError(f"vocabulaire : colonnes attendues {', '.join(COLUMNS)}")
    entries, seen = [], set()
    for row in reader:
        where = f"vocabulaire, ligne {reader.line_num}"
        if None in row or any(not (row[c] or "").strip() for c in COLUMNS[:-1]):
            raise ValueError(f"{where} : champ manquant ou en trop")
        if row["nature"] not in NATURES:
            raise ValueError(f"{where} : nature {row['nature']!r} inconnue (parmi {', '.join(NATURES)})")
        word = normalize(row["mot_courant"])
        if word in seen:
            raise ValueError(f"{where} : {row['mot_courant']!r} est en double")
        seen.add(word)
        exceptions = tuple(normalize(e) for e in (row["sauf"] or "").split(";") if e.strip())
        entries.append(Entry(word, row["terme_legal"], row["source"], row["preuve"], exceptions))
    return Vocabulary(entries, hashlib.sha256(raw).hexdigest())
