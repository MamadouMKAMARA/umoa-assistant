"""Caches disque et déchargement d'Ollama pour des runs rapides (ticket 08b).

Un cache est un dossier de fichiers JSON, un par clé (empreinte SHA-256). Il ne change aucun
score : il rend ce qui a été calculé la première fois, et ses clés portent tout ce dont le
résultat dépend.
"""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np


def sha256_json(value) -> str:
    """Empreinte SHA-256 d'une valeur JSON, sérialisation stable (clés triées)."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DiskCache:
    """Stockage JSON sur disque : un fichier `<sha256 de la clé>.json` par entrée."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        return self.directory / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"

    def get(self, key: str):
        """L'objet rangé sous `key`, ou None s'il n'y en a pas."""
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, obj) -> None:
        """Range `obj` (JSON) sous `key` ; crée le dossier au besoin."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(key).write_text(json.dumps(obj), encoding="utf-8")


class PrecomputedEmbeddings:
    """Vecteurs des questions calculés d'avance (phase 1 d'un run en deux phases).

    Chaque question est embarquée seule, un appel par question, comme le fait `Index.search`
    (le résultat ne dépend donc pas du lot). L'objet se rappelle comme une fonction
    `embed(textes)` : il rend les vecteurs déjà calculés, sans jamais appeler le vrai
    `embed`. `info[question]` donne `{"source": "ollama" | "cache", "duration_ms": x}`.

    La clé du cache porte la question, le modèle, son digest et la machine (`platform.node()`
    et `platform.machine()`) : d'une machine à l'autre (Mac, cluster GPU, D-020), les vecteurs
    diffèrent aux dernières décimales, donc un cache copié ailleurs ne sert pas.
    """

    def __init__(self, questions, embed, model: str, digest, cache=None, clock=time.perf_counter):
        self.vectors = {}
        self.info = {}
        for question in questions:
            if question in self.vectors:
                continue
            start = clock()
            key = sha256_json([question, model, digest, [platform.node(), platform.machine()]])
            cached = cache.get(key) if cache is not None else None
            if cached is None:
                vector = [float(x) for x in np.asarray(embed([question]), dtype=float)[0]]
                if cache is not None:
                    cache.put(key, vector)
                source = "ollama"
            else:
                vector, source = cached, "cache"
            self.vectors[question] = vector
            self.info[question] = {"source": source, "duration_ms": (clock() - start) * 1000}

    def __call__(self, texts) -> np.ndarray:
        """Les vecteurs des `texts` (des questions de la phase 1) ; ValueError sinon.

        Une question absente est une erreur plutôt qu'un appel à Ollama, qui rechargerait
        le modèle en mémoire sans prévenir.
        """
        missing = [t for t in texts if t not in self.vectors]
        if missing:
            raise ValueError(
                f"question inconnue de la phase 1 (embedding non précalculé) : {missing[0]!r}"
            )
        return np.array([self.vectors[t] for t in texts], dtype=float)


class CachedReranker:
    """Enveloppe d'un reranker : rend les scores déjà calculés pour la même question.

    Même interface que `CrossEncoderReranker` (`name`, `describe()`, `rerank`, `truncated`),
    plus `source` du dernier appel (`"model"` ou `"cache"`). La clé porte la question, les
    empreintes des textes dans l'ordre et l'empreinte de `describe()` : tout ce dont le
    score dépend. Tout ou rien : si l'entrée manque, les N textes sont notés en un seul appel,
    car en fp16 un score peut dépendre du lot où la paire est calculée.
    """

    def __init__(self, inner, cache):
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.truncated = 0
        self.source = "model"

    def describe(self) -> dict:
        return self.inner.describe()

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        key = sha256_json(
            [question, [sha256_json(t) for t in texts], sha256_json(self.inner.describe())]
        )
        entry = self.cache.get(key)
        if entry is None:
            scores = self.inner.rerank(question, texts)
            self.truncated = self.inner.truncated
            self.cache.put(key, {"scores": scores, "truncated": self.truncated})
            self.source = "model"
            return scores
        self.truncated = entry["truncated"]
        self.source = "cache"
        return entry["scores"]


def unload_ollama(model: str, client=None) -> None:
    """Décharge `model` de la mémoire d'Ollama tout de suite (`keep_alive: 0`).

    Par défaut le client est le module `ollama` ; il est injectable pour les tests.
    """
    if client is None:
        import ollama

        client = ollama
    client.embed(model=model, input=[], keep_alive=0)
