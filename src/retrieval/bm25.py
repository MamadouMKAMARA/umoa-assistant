"""Recherche lexicale BM25, écrite à la main (ticket 07 de la phase 2, D-005 étape 3).

Aucun service, aucune dépendance : l'index se construit en mémoire depuis les chunks de
l'index dense, sur le même texte (`chunk["texte"]`).
"""
import copy
import hashlib
import math
import re
import unicodedata

# Mots vides français (articles, prépositions, pronoms, auxiliaires courants) et élisions
# (l', d', qu', n', s', j', c', m', t' : l'apostrophe coupe le mot, il reste la lettre).
# Les nombres ne sont jamais retirés. Liste consignée par son empreinte dans config.yaml.
STOPWORDS = frozenset("""
a au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me
meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes
toi ton tu un une vos votre vous c d j l m n s t y
est sont ete etre etait fut sera seront soit ont avoir a eu
""".split())
SPLIT = r"[^a-z0-9]+"


def tokenize(text: str) -> list[str]:
    """Minuscules, accents retirés, découpe sur tout ce qui n'est ni lettre ni chiffre.

    Les mots vides et les élisions sont retirés ; les nombres (« 72 », « 021 », « 1er »)
    sont gardés.
    """
    # Les ligatures ne se décomposent pas en NFD : on les écrit en toutes lettres.
    text = text.lower().replace("œ", "oe").replace("æ", "ae")
    decomposed = unicodedata.normalize("NFD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return [t for t in re.split(SPLIT, plain) if t and t not in STOPWORDS]


K1 = 1.5
B = 0.75


class BM25Index:
    """Index BM25 en mémoire sur le champ `texte` des chunks.

    idf = ln((N - df + 0,5) / (df + 0,5) + 1), toujours positif ;
    score = somme sur les termes de la question de idf × tf (k1 + 1) / (tf + k1 (1 - b + b |d| / avgdl)).
    """

    def __init__(self, chunks: list[dict], k1: float = K1, b: float = B):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.term_counts = []
        doc_freq: dict[str, int] = {}
        for chunk in self.chunks:
            counts: dict[str, int] = {}
            for token in tokenize(chunk["texte"]):
                counts[token] = counts.get(token, 0) + 1
            self.term_counts.append(counts)
            for token in counts:
                doc_freq[token] = doc_freq.get(token, 0) + 1
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        n = len(self.chunks)
        self.idf = {t: math.log((n - df + 0.5) / (df + 0.5) + 1) for t, df in doc_freq.items()}

    def search(self, question: str, k: int) -> list[dict]:
        """Les chunks de score strictement positif, du meilleur au moins bon, au plus k."""
        if k < 1:
            raise ValueError(f"k doit valoir au moins 1 (reçu {k})")
        if self.avg_length == 0:  # aucun terme indexé : rien à trouver
            return []
        terms = set(tokenize(question))  # un terme répété dans la question compte une fois
        scored = []
        for i, counts in enumerate(self.term_counts):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda pair: -pair[0])  # tri stable : à égalité, l'ordre des chunks
        return [{**copy.deepcopy(self.chunks[i]), "score": score} for score, i in scored[:k]]


def tokenization_config(stopwords=STOPWORDS) -> dict:
    """Description de la tokenisation pour `config.yaml` (le nombre et l'empreinte de la liste)."""
    listing = "\n".join(sorted(stopwords))
    return {
        "lowercase": True,
        "strip_accents": True,
        "split": SPLIT,
        "stopwords": len(stopwords),
        "stopwords_sha": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        "stemming": "none",
    }
