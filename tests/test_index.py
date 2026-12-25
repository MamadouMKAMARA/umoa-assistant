"""Tests de l'index dense (`src/retrieval/index.py`, ticket 05, D-012).

La fonction d'embedding est injectée : les tests fabriquent des vecteurs minuscules.
Les tests d'intégration appellent le vrai bge-m3 et sont sautés si Ollama ne répond pas.
"""
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.ingest.chunking import chunk_text
from src.ingest.structure import locate_parts
from src.retrieval.index import build_corpus_index, build_index, embedding_digest, load, ollama_embed


def make_chunk(chunk_id, texte="texte", texte_id="LBC-01", articles=(1,), parties=("dispositif",)):
    return {
        "chunk_id": chunk_id,
        "texte_id": texte_id,
        "articles": list(articles),
        "parties": list(parties),
        "start": 0,
        "end": len(texte),
        "texte": texte,
    }


def table_embed(table, counter=None):
    """Faux embed : `table[texte]` -> vecteur ; compte les appels et les textes embarqués."""

    def embed(texts):
        if counter is not None:
            counter.append(len(texts))
        return np.array([table[t] for t in texts], dtype=float)

    return embed


CHUNKS_ABC = [make_chunk("A", "a"), make_chunk("B", "b"), make_chunk("C", "c")]
CHUNKING = {"strategy": "fixed", "size": 1000, "overlap": 200}


def abc_index(extra=None, counter=None):
    table = {"a": [1, 0], "b": [0.8, 0.6], "c": [0, 1], "q": [0.7, 0.7]}
    table.update(extra or {})
    return build_index(CHUNKS_ABC, table_embed(table, counter), "fake", CHUNKING)


# 1. Classement par similarité cosinus, scores décroissants
def test_search_ranks_by_cosine_with_decreasing_scores():
    table = {"a": [1, 0], "b": [0.8, 0.6], "c": [0, 1], "q": [8, 6]}
    index = build_index(CHUNKS_ABC, table_embed(table), "fake", CHUNKING)
    results = index.search("q", 3)
    assert [r["chunk_id"] for r in results] == ["B", "A", "C"]
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert scores == pytest.approx([1.0, 0.8, 0.6])  # cosinus calculés à la main


# 2. Un chunk de grande norme mais d'angle plus large ne passe pas devant un chunk mieux aligné
def test_large_norm_chunk_does_not_beat_better_aligned_short_chunk():
    chunks = [make_chunk("LONG", "long"), make_chunk("SHORT", "short")]
    table = {"long": [10, 10], "short": [0.1, 0], "q": [1, 0]}  # LONG : 45 degrés ; SHORT : 0
    index = build_index(chunks, table_embed(table), "fake", CHUNKING)
    results = index.search("q", 2)
    assert [r["chunk_id"] for r in results] == ["SHORT", "LONG"]
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["score"] == pytest.approx(2**-0.5)


# 3. k plus grand que l'index : tout est rendu ; égalités départagées par l'ordre des chunks
def test_k_larger_than_index_returns_every_chunk():
    results = abc_index().search("q", 50)
    assert len(results) == 3


def test_tied_scores_keep_chunk_order():
    chunks = [make_chunk(f"C{i:02d}", f"t{i}") for i in range(40)]
    table = {f"t{i}": [1, 0] for i in range(40)} | {"q": [1, 0]}  # 40 scores identiques
    index = build_index(chunks, table_embed(table), "fake", CHUNKING)
    assert [r["chunk_id"] for r in index.search("q", 40)] == [f"C{i:02d}" for i in range(40)]


# 4. Chaque résultat porte les métadonnées du chunk et un score float Python
def test_result_carries_chunk_metadata_and_python_float_score():
    chunk = make_chunk("A", "a", texte_id="LBC-02", articles=(3, 4), parties=("dispositif",))
    chunk["start"], chunk["end"] = 10, 11
    table = {"a": [1, 0], "q": [1, 0]}
    result = build_index([chunk], table_embed(table), "fake", CHUNKING).search("q", 1)[0]
    for key in ("chunk_id", "texte_id", "articles", "parties", "start", "end", "texte"):
        assert result[key] == chunk[key]
    assert type(result["score"]) is float
    json.dumps(result)  # ne doit pas planter
    result["articles"].append(99)
    assert chunk["articles"] == [3, 4]  # copie : le chunk de l'index n'est pas modifié


# 5. Sauvé puis relu : mêmes résultats, scores exactement égaux, sans rappeler embed sur les chunks
def test_saved_then_loaded_index_gives_identical_results_without_embedding_chunks(tmp_path):
    table = {"a": [1, 0], "b": [0.8, 0.6], "c": [0, 1], "q": [0.7, 0.7]}
    index = build_index(CHUNKS_ABC, table_embed(table), "fake", CHUNKING, digest="d1")
    index.save(tmp_path / "idx")
    assert sorted(p.name for p in (tmp_path / "idx").iterdir()) == [
        "chunks.jsonl", "meta.json", "vectors.npy",
    ]  # fmt: skip
    calls = []
    loaded = load(tmp_path / "idx", table_embed(table, calls), "fake")
    assert calls == []  # rien n'est embarqué au chargement
    assert loaded.search("q", 3) == index.search("q", 3)  # chunks et scores exactement égaux
    assert calls == [1]  # seule la question est embarquée
    meta = json.loads((tmp_path / "idx" / "meta.json").read_text(encoding="utf-8"))
    chunks_sha = hashlib.sha256((tmp_path / "idx" / "chunks.jsonl").read_bytes()).hexdigest()
    assert meta == {
        "model": "fake", "digest": "d1", "chunking": CHUNKING, "corpus_sha": {},
        "chunks_sha": chunks_sha, "n_chunks": 3, "dim": 2,
    }  # fmt: skip


# 6. load refuse un index incohérent ou construit avec un autre modèle
def test_load_refuses_vector_count_different_from_chunk_count(tmp_path):
    abc_index().save(tmp_path)
    np.save(tmp_path / "vectors.npy", np.load(tmp_path / "vectors.npy")[:2])  # 2 vecteurs, 3 chunks
    with pytest.raises(ValueError, match="vecteurs"):
        load(tmp_path, table_embed({}), "fake")


def test_load_refuses_an_index_built_with_another_model(tmp_path):
    abc_index().save(tmp_path)
    with pytest.raises(ValueError, match="modèle"):
        load(tmp_path, table_embed({}), "bge-m3")


# 7. Une question d'une autre dimension que l'index est une erreur claire
def test_question_vector_of_another_dimension_is_a_clear_error():
    index = abc_index(extra={"q3": [1, 0, 0]})
    with pytest.raises(ValueError, match=r"question \(3\).*index \(2\)"):
        index.search("q3", 3)


def ollama_has_bge_m3() -> bool:
    try:
        import ollama

        return any(m.model in {"bge-m3", "bge-m3:latest"} for m in ollama.list().models)
    except Exception:
        return False


def needs_ollama(test):
    """Test d'intégration : marqué `ollama`, sauté si bge-m3 n'est pas servi."""
    skip = pytest.mark.skipif(not ollama_has_bge_m3(), reason="Ollama ou bge-m3 absent")
    return pytest.mark.ollama(skip(test))


# 8. Intégration avec le vrai bge-m3 : forme des vecteurs et recherche de k chunks
@needs_ollama
def test_bge_m3_returns_nonzero_1024_dimensional_vectors():
    vectors = ollama_embed("bge-m3")(["première phrase", "deuxième phrase", "troisième"])
    assert vectors.shape == (3, 1024)
    assert (np.linalg.norm(vectors, axis=1) > 0).all()


@needs_ollama
def test_index_of_three_real_chunks_returns_k_results():
    chunks = [make_chunk(f"R{i}", t) for i, t in enumerate(["un texte", "autre texte", "encore"])]
    index = build_index(chunks, ollama_embed("bge-m3"), "bge-m3", CHUNKING)
    assert len(index.search("un texte", 2)) == 2


# 9. Digest du modèle d'embedding, lu via ollama.list()
def fake_client(models):
    listing = SimpleNamespace(models=[SimpleNamespace(model=n, digest=d) for n, d in models])
    return SimpleNamespace(list=lambda: listing)


@pytest.mark.parametrize("listed", ["bge-m3:latest", "bge-m3"])
def test_embedding_digest_picks_the_requested_model(listed):
    client = fake_client([("qwen2.5:3b", "aaa"), (listed, "bbb")])
    assert embedding_digest("bge-m3", client) == "bbb"


def test_embedding_digest_raises_when_model_is_absent():
    with pytest.raises(LookupError, match="bge-m3"):
        embedding_digest("bge-m3", fake_client([("qwen2.5:3b", "aaa")]))


@needs_ollama
def test_real_bge_m3_digest_starts_with_known_prefix():
    assert embedding_digest("bge-m3").startswith("790764642607")


# 10. Construction sur les 6 textes (faux embed, vraies pages) ; l'index n'est pas versionné
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "corpus" / "processed"
needs_corpus = pytest.mark.skipif(
    not all((PROCESSED / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)),
    reason="corpus/processed absent",
)


@needs_corpus
def test_corpus_index_has_as_many_chunks_as_the_sum_of_chunk_text_per_text():
    with open(ROOT / "corpus" / "inventaire.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = 0
    for row in rows:
        path = PROCESSED / row["id"] / "pages.jsonl"
        pages = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        text, spans = locate_parts(pages)
        starts = [(0, 0)]  # seul le nombre de chunks compte ici
        expected += len(chunk_text(text, spans, starts, row, size=1000, overlap=200))
    assert len(rows) == 6
    fake = lambda texts: np.ones((len(texts), 4))  # noqa: E731
    index = build_corpus_index(PROCESSED, ROOT / "corpus" / "inventaire.csv", fake, "fake")
    assert len(index.chunks) == expected
    assert index.chunking == {"strategy": "fixed", "size": 1000, "overlap": 200}
    assert {c["texte_id"] for c in index.chunks} == {r["id"] for r in rows}


def test_built_index_is_not_versioned():
    out = subprocess.run(
        ["git", "check-ignore", "indexes/bge-m3/vectors.npy"], cwd=ROOT, capture_output=True
    )
    assert out.returncode == 0  # 0 : le chemin est ignoré


# Audit 6 : « bge-m3 » et « bge-m3:latest » désignent le même modèle
@pytest.mark.parametrize("saved, asked", [("bge-m3", "bge-m3:latest"), ("bge-m3:latest", "bge-m3")])
def test_load_accepts_equivalent_model_names(tmp_path, saved, asked):
    table = {"a": [1, 0], "b": [0.8, 0.6], "c": [0, 1]}
    build_index(CHUNKS_ABC, table_embed(table), saved, CHUNKING).save(tmp_path)
    assert load(tmp_path, table_embed(table), asked).model == saved


# Audit 7 : meta.json est vérifié (n_chunks, dim, empreinte de chunks.jsonl)
@pytest.mark.parametrize("field, value, message", [("n_chunks", 4, "n_chunks"), ("dim", 3, "dim")])
def test_load_checks_n_chunks_and_dim_of_meta(tmp_path, field, value, message):
    abc_index().save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    meta[field] = value
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load(tmp_path, table_embed({}), "fake")


def test_load_refuses_chunks_file_from_another_build_of_same_size(tmp_path):
    abc_index().save(tmp_path)
    other = tmp_path / "other"
    other_chunks = [make_chunk("X1", "a"), make_chunk("X2", "b"), make_chunk("X3", "c")]
    table = {"a": [1, 0], "b": [0.8, 0.6], "c": [0, 1]}
    build_index(other_chunks, table_embed(table), "fake", CHUNKING).save(other)
    (tmp_path / "chunks.jsonl").write_bytes((other / "chunks.jsonl").read_bytes())
    with pytest.raises(ValueError, match="chunks.jsonl"):
        load(tmp_path, table_embed({}), "fake")


# Audit 8 : k invalide et vecteurs de norme nulle
@pytest.mark.parametrize("k", [0, -1])
def test_search_refuses_k_below_one(k):
    with pytest.raises(ValueError, match="k"):
        abc_index().search("q", k)


def test_search_refuses_a_zero_norm_question_vector():
    with pytest.raises(ValueError, match="norme nulle"):
        abc_index(extra={"z": [0, 0]}).search("z", 3)


def test_build_refuses_a_zero_norm_chunk_vector():
    table = {"a": [1, 0], "b": [0, 0], "c": [0, 1]}
    with pytest.raises(ValueError, match="norme nulle"):
        build_index(CHUNKS_ABC, table_embed(table), "fake", CHUNKING)
