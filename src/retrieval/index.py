"""Index dense des chunks et recherche par similarité cosinus (ticket 05, D-012).

La fonction d'embedding est injectée : `embed(textes) -> matrice (n, dim)`.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.ingest.chunking import chunk_text
from src.ingest.cleaning import CLEANING_RULES, clean_pages, rules_sha
from src.ingest.dispositions import structure_text
from src.ingest.structure import concatenate, locate_parts


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalise chaque ligne en norme L2 (le produit scalaire devient le cosinus)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("vecteur de norme nulle : le cosinus n'est pas défini")
    return vectors / norms


def canonical_model(name: str) -> str:
    """Nom complet d'un modèle Ollama : sans étiquette, c'est `:latest`."""
    return name if ":" in name else f"{name}:latest"


def _same_model(a: str, b: str) -> bool:
    """« bge-m3 » et « bge-m3:latest » désignent le même modèle Ollama."""
    return canonical_model(a) == canonical_model(b)


class Index:
    """Chunks et leurs vecteurs normalisés ; recherche exhaustive."""

    def __init__(
        self, chunks, vectors, embed, model, chunking, digest=None, corpus_sha=None, skipped=None
    ):
        self.skipped = skipped or {}  # texte_id -> rapport, textes non indexés (dispositions)
        self.chunks = chunks
        self.vectors = vectors
        self.embed = embed
        self.model = model
        self.chunking = chunking
        self.digest = digest
        self.corpus_sha = corpus_sha or {}

    def search(self, question: str, k: int) -> list[dict]:
        """Les k chunks les plus proches de la question, chacun avec son `score`.

        Tri stable : à score égal, l'ordre des chunks est conservé.
        """
        if k < 1:
            raise ValueError(f"k doit valoir au moins 1 (reçu {k})")
        query = _normalize(np.asarray(self.embed([question]), dtype=float))[0]
        if query.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"dimension de la question ({query.shape[0]}) différente de celle de "
                f"l'index ({self.vectors.shape[1]})"
            )
        scores = self.vectors @ query
        order = np.argsort(-scores, kind="stable")[:k]
        return [{**copy.deepcopy(self.chunks[i]), "score": float(scores[i])} for i in order]

    def save(self, directory) -> None:
        """Écrit vectors.npy, chunks.jsonl et meta.json dans `directory`."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        chunks_sha = hashlib.sha256((directory / "chunks.jsonl").read_bytes()).hexdigest()
        meta = {
            "model": self.model,
            "digest": self.digest,
            "chunking": self.chunking,
            "corpus_sha": self.corpus_sha,
            "chunks_sha": chunks_sha,
            "n_chunks": len(self.chunks),
            "dim": int(self.vectors.shape[1]),
        }
        if self.skipped:  # absent de la baseline : son meta.json reste identique
            meta["skipped"] = self.skipped
        (directory / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def build_index(
    chunks, embed, model: str, chunking: dict, batch_size: int = 32,
    digest: str | None = None, corpus_sha: dict | None = None, skipped: dict | None = None,
) -> Index:
    """Embarque les textes des chunks par lots et normalise les vecteurs."""
    texts = [c["texte"] for c in chunks]
    batches = [np.asarray(embed(texts[i : i + batch_size]), dtype=float)
               for i in range(0, len(texts), batch_size)]  # fmt: skip
    vectors = np.vstack(batches)
    return Index(
        list(chunks), _normalize(vectors), embed, model, chunking, digest, corpus_sha, skipped
    )


def load(directory, embed, model: str) -> Index:
    """Relit un index sauvé ; n'appelle pas `embed` sur les chunks.

    Refuse un autre modèle, un fichier de chunks d'un autre build (empreinte), un nombre
    de chunks ou une dimension qui contredisent `meta.json`, ou des vecteurs nuls.
    """
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if not _same_model(meta["model"], model):
        raise ValueError(f"index construit avec le modèle {meta['model']!r}, pas {model!r}")
    chunks_bytes = (directory / "chunks.jsonl").read_bytes()
    if hashlib.sha256(chunks_bytes).hexdigest() != meta.get("chunks_sha"):
        raise ValueError("chunks.jsonl ne correspond pas à l'empreinte de meta.json (autre build ?)")
    vectors = np.load(directory / "vectors.npy")
    chunks = [json.loads(line) for line in chunks_bytes.decode("utf-8").splitlines()]
    if len(vectors) != len(chunks):
        raise ValueError(f"{len(vectors)} vecteurs pour {len(chunks)} chunks : index incohérent")
    if meta["n_chunks"] != len(chunks):
        raise ValueError(f"n_chunks = {meta['n_chunks']} dans meta.json, {len(chunks)} chunks lus")
    if meta["dim"] != vectors.shape[1]:
        raise ValueError(f"dim = {meta['dim']} dans meta.json, vecteurs de dimension {vectors.shape[1]}")
    if (np.linalg.norm(vectors, axis=1) == 0).any():
        raise ValueError("vecteur de norme nulle dans l'index")
    return Index(
        chunks, vectors, embed, meta["model"], meta["chunking"], meta["digest"],
        meta.get("corpus_sha"), meta.get("skipped"),
    )  # fmt: skip


def ollama_embed(model: str = "bge-m3"):
    """Fonction d'embedding locale via Ollama. Aucun préfixe d'instruction sur la question."""
    import ollama

    def embed(texts: list[str]) -> np.ndarray:
        return np.array(ollama.embed(model=model, input=list(texts))["embeddings"], dtype=float)

    return embed


def embedding_digest(model: str, client=None) -> str:
    """Digest du modèle d'embedding installé, pour `config.yaml`.

    « bge-m3 » et « bge-m3:latest » désignent le même modèle. `client` est injectable.
    """
    if client is None:
        import ollama

        client = ollama
    wanted = {model, f"{model}:latest"}
    for entry in client.list().models:
        if entry.model in wanted:
            return entry.digest
    raise LookupError(f"modèle {model!r} absent d'Ollama")


# --- Construction sur le corpus ---

ROOT = Path(__file__).resolve().parent.parent.parent
INDEX_DIR = ROOT / "indexes" / "bge-m3"
EMBEDDING_MODEL = "bge-m3"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
CHUNKING = {"strategy": "fixed", "size": CHUNK_SIZE, "overlap": CHUNK_OVERLAP}


STRATEGIES = ("fixed", "dispositions")
# Au-delà, le modèle d'embedding risque de tronquer le chunk : on avertit à la construction.
LONG_CHUNK = 8000


def build_corpus_index(
    corpus_dir, inventory_path, embed, model: str, digest=None,
    chunking: str = "fixed", log=print, cleaning: list[str] | None = None,
) -> Index:
    """Index de tous les textes de l'inventaire : pages.jsonl -> parties -> chunks -> vecteurs.

    `chunking` : « fixed » (baseline, chunks de taille fixe) ou « dispositions » (un chunk
    par article, annexe ou préambule). Avec « dispositions », un texte qui échoue au contrôle
    de structure est sauté : `log` reçoit un message qui le nomme et dit pourquoi.
    `cleaning` : règles de nettoyage des pages (`CLEANING_RULES`), appliquées avant le
    découpage ; vide ou absent, les pages restent celles de `pages.jsonl` (run 05 rejouable).
    """
    cleaning = list(cleaning or [])
    if chunking not in STRATEGIES:
        raise ValueError(f"stratégie de découpage inconnue : {chunking!r} (parmi {STRATEGIES})")
    with open(inventory_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    chunks = []
    corpus_sha = {}
    skipped = {}
    for row in sorted(rows, key=lambda r: r["id"]):
        path = Path(corpus_dir) / row["id"] / "pages.jsonl"
        corpus_sha[row["id"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        pages = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        pages = clean_pages(pages, cleaning)
        if chunking == "dispositions":
            result = structure_text(pages, row)
            if result.report:
                skipped[row["id"]] = result.report
                log(f"{row['id']} non indexé : structure invalide ({' ; '.join(result.report)})")
            for chunk in result.chunks:
                if len(chunk["texte"]) > LONG_CHUNK:
                    log(f"chunk long : {chunk['chunk_id']} fait {len(chunk['texte'])} caractères")
            chunks += result.chunks
            continue
        text, spans = locate_parts(pages)
        _, page_starts = concatenate(pages)
        chunks += chunk_text(text, spans, page_starts, row, CHUNK_SIZE, CHUNK_OVERLAP)
    description = dict(CHUNKING) if chunking == "fixed" else {"strategy": "dispositions"}
    if cleaning:  # clé absente quand rien n'est nettoyé : les index existants restent identiques
        description["cleaning"] = cleaning
        description["cleaning_sha"] = rules_sha()  # version des règles (contrôlée au run)
    return build_index(
        chunks, embed, model, description, digest=digest, corpus_sha=corpus_sha, skipped=skipped
    )


def check_fresh(index: Index, corpus_dir, text_ids: list[str], installed_digest: str) -> None:
    """Refuse un index périmé : `pages.jsonl` modifié depuis le build, ou autre digest du modèle.

    Limite connue : l'empreinte de l'inventaire n'est pas enregistrée, un changement de
    métadonnées dans `corpus/inventaire.csv` n'est donc pas détecté.
    """
    current = {
        t: hashlib.sha256((Path(corpus_dir) / t / "pages.jsonl").read_bytes()).hexdigest()
        for t in text_ids
        if (Path(corpus_dir) / t / "pages.jsonl").exists()
    }
    stale = [t for t in sorted(set(index.corpus_sha) | set(current))
             if index.corpus_sha.get(t) != current.get(t)]  # fmt: skip
    if stale:
        raise ValueError(f"index périmé : pages.jsonl a changé pour {stale}. Le reconstruire.")
    if installed_digest != index.digest:
        raise ValueError(
            f"digest du modèle {index.model} installé ({installed_digest}) différent de celui "
            f"de l'index ({index.digest}). Reconstruire l'index."
        )


def main(argv: list[str] | None = None) -> None:
    """`python -m src.retrieval.index build` : construit un index (bge-m3 via Ollama).

    Sans option : `indexes/bge-m3/` (baseline, chunks de taille fixe). Avec
    `--chunking dispositions` : `indexes/bge-m3-dispositions/`, sans toucher à la baseline.
    Avec `--cleaning` : nettoyage des pages (`CLEANING_RULES`), dossier suffixé « -nettoyage ».
    """
    parser = argparse.ArgumentParser(description="Construit l'index dense des 6 textes.")
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--model", default=EMBEDDING_MODEL)
    parser.add_argument("--chunking", choices=STRATEGIES, default="fixed")
    parser.add_argument("--cleaning", action="store_true",
                        help="nettoie les pages avant le découpage (index dans un dossier à part)")  # fmt: skip
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    # Le dossier par défaut dépend de la stratégie ; `ROOT` est lu ici, à l'appel.
    name = "bge-m3" if args.chunking == "fixed" else "bge-m3-dispositions"
    if args.cleaning:
        name += "-nettoyage"
    out = args.out or ROOT / "indexes" / name
    index = build_corpus_index(
        ROOT / "corpus" / "processed", ROOT / "corpus" / "inventaire.csv",
        ollama_embed(args.model), args.model, embedding_digest(args.model),
        chunking=args.chunking, cleaning=CLEANING_RULES if args.cleaning else None,
    )  # fmt: skip
    index.save(out)
    print(f"{len(index.chunks)} chunks, dimension {index.vectors.shape[1]}, écrit dans {out}")


if __name__ == "__main__":
    main()
