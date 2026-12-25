"""Tests du cache disque, du reranker en cache et des embeddings précalculés (ticket 08b)."""
import numpy as np
import pytest

from src.retrieval.cache import DiskCache


# Point 6 : cache des vecteurs, relecture ; socle commun : le cache disque
def test_disk_cache_returns_what_was_put_and_none_for_an_unknown_key(tmp_path):
    cache = DiskCache(tmp_path / "nouveau" / "dossier")  # dossier créé au besoin
    assert cache.get("clé") is None
    cache.put("clé", {"scores": [0.1, 2.5], "truncated": 1})
    assert cache.get("clé") == {"scores": [0.1, 2.5], "truncated": 1}
    assert DiskCache(tmp_path / "nouveau" / "dossier").get("clé") == {
        "scores": [0.1, 2.5], "truncated": 1,
    }  # relu depuis le disque par une autre instance


class RecordingEmbed:
    """Embed factice : journalise chaque appel ; le vecteur dépend du texte seul."""

    def __init__(self, journal=None):
        self.calls = []
        self.journal = journal

    def __call__(self, texts):
        self.calls.append(list(texts))
        if self.journal is not None:
            self.journal.append(("embed", list(texts)))
        return np.array([[float(len(t)), 0.1] for t in texts])


def ticking_clock(step=0.5):
    """Horloge factice : chaque lecture avance de `step` seconde."""
    state = {"now": 0.0}

    def clock():
        state["now"] += step
        return state["now"]

    return clock


# Point 3 : une question par appel en phase 1 ; point 9 : source et durée par question
def test_precomputing_embeds_one_question_per_call_and_reports_source_and_duration():
    from src.retrieval.cache import PrecomputedEmbeddings

    embed = RecordingEmbed()
    pre = PrecomputedEmbeddings(["q1", "question 2"], embed, "m", "d", clock=ticking_clock())
    assert embed.calls == [["q1"], ["question 2"]]
    assert pre.info == {
        "q1": {"source": "ollama", "duration_ms": 500.0},
        "question 2": {"source": "ollama", "duration_ms": 500.0},
    }


def test_precomputed_embeddings_give_back_the_vectors_without_calling_embed_again():
    from src.retrieval.cache import PrecomputedEmbeddings

    embed = RecordingEmbed()
    pre = PrecomputedEmbeddings(["q1", "question 2"], embed, "m", "d")
    calls_before = len(embed.calls)
    np.testing.assert_array_equal(pre(["question 2"]), [[10.0, 0.1]])
    assert len(embed.calls) == calls_before


# Point 4 : question absente de la phase 1 -> erreur explicite, aucun appel Ollama
def test_a_question_missing_from_phase_one_raises_without_calling_embed():
    from src.retrieval.cache import PrecomputedEmbeddings

    embed = RecordingEmbed()
    pre = PrecomputedEmbeddings(["q1"], embed, "m", "d")
    calls_before = len(embed.calls)
    with pytest.raises(ValueError, match="inconnue"):
        pre(["autre question"])
    assert len(embed.calls) == calls_before


# Point 6 : cache des vecteurs, relu sans embed ; autre digest ou autre question -> absent
def test_cached_question_vectors_are_read_back_exactly_without_calling_embed(tmp_path):
    from src.retrieval.cache import PrecomputedEmbeddings

    cache = DiskCache(tmp_path)
    first = RecordingEmbed()
    cold = PrecomputedEmbeddings(["q1"], first, "m", "d", cache=cache)
    second = RecordingEmbed()
    warm = PrecomputedEmbeddings(["q1"], second, "m", "d", cache=cache, clock=ticking_clock())
    assert second.calls == []
    assert warm.info["q1"] == {"source": "cache", "duration_ms": 500.0}
    np.testing.assert_array_equal(warm(["q1"]), cold(["q1"]))  # aller-retour JSON exact


def test_the_vector_cache_misses_when_the_digest_or_the_question_differs(tmp_path):
    from src.retrieval.cache import PrecomputedEmbeddings

    cache = DiskCache(tmp_path)
    PrecomputedEmbeddings(["q1"], RecordingEmbed(), "m", "d", cache=cache)
    embed = RecordingEmbed()
    other = PrecomputedEmbeddings(["q1", "q2"], embed, "m", "autre digest", cache=cache)
    assert embed.calls == [["q1"], ["q2"]]
    assert {v["source"] for v in other.info.values()} == {"ollama"}
    embed = RecordingEmbed()
    again = PrecomputedEmbeddings(["q1", "q2"], embed, "m", "d", cache=cache)
    assert embed.calls == [["q2"]]  # q1 en cache, q2 absente
    assert again.info["q1"]["source"] == "cache"


# Constat d'audit 2 : un cache copié d'une autre machine (D-020 : vecteurs différents aux
# dernières décimales) ne doit pas servir.
@pytest.mark.parametrize("field", ["node", "machine"])
def test_the_vector_cache_misses_when_the_machine_differs(tmp_path, monkeypatch, field):
    import platform

    from src.retrieval.cache import PrecomputedEmbeddings

    cache = DiskCache(tmp_path)
    monkeypatch.setattr(platform, "node", lambda: "mac")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    PrecomputedEmbeddings(["q1"], RecordingEmbed(), "m", "d", cache=cache)
    monkeypatch.setattr(platform, field, lambda: "cluster")
    embed = RecordingEmbed()
    other = PrecomputedEmbeddings(["q1"], embed, "m", "d", cache=cache)
    assert embed.calls == [["q1"]] and other.info["q1"]["source"] == "ollama"
    monkeypatch.undo()
    monkeypatch.setattr(platform, "node", lambda: "mac")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    embed = RecordingEmbed()
    PrecomputedEmbeddings(["q1"], embed, "m", "d", cache=cache)
    assert embed.calls == []  # la même machine retrouve son entrée


class InnerReranker:
    """Reranker factice : score = longueur du texte ; journalise ses appels."""

    name = "inner"

    def __init__(self, truncated=2, description=None, journal=None):
        self.calls = []
        self.truncated = 0
        self._truncated = truncated
        self._description = description or {"model": "m", "dtype": "float16"}
        self.journal = journal

    def describe(self):
        return dict(self._description)

    def rerank(self, question, texts):
        self.calls.append((question, list(texts)))
        if self.journal is not None:
            self.journal.append(("rerank", question))
        self.truncated = self._truncated
        return [float(len(t)) + 0.1 for t in texts]


# Point 7 : cache du reranker, entrée = N scores + truncated ; point 9 : source
def test_cached_reranker_reads_scores_and_truncated_back_without_calling_the_model(tmp_path):
    from src.retrieval.cache import CachedReranker

    cache = DiskCache(tmp_path)
    cold_inner = InnerReranker()
    cold = CachedReranker(cold_inner, cache)
    scores = cold.rerank("q", ["aa", "b"])
    assert (cold.source, cold.truncated, scores) == ("model", 2, [2.1, 1.1])
    warm_inner = InnerReranker(truncated=99)
    warm = CachedReranker(warm_inner, cache)
    assert warm.rerank("q", ["aa", "b"]) == scores
    assert (warm.source, warm.truncated, warm_inner.calls) == ("cache", 2, [])


def test_cached_reranker_exposes_the_interface_of_the_inner_one(tmp_path):
    from src.retrieval.cache import CachedReranker

    inner = InnerReranker()
    wrapped = CachedReranker(inner, DiskCache(tmp_path))
    assert wrapped.name == "inner"
    assert wrapped.describe() == inner.describe()


@pytest.mark.parametrize(
    "question, texts, description",
    [
        ("autre question", ["aa", "b"], None),
        ("q", ["aa", "c"], None),  # un texte différent
        ("q", ["b", "aa"], None),  # même réservoir, autre ordre
        ("q", ["aa", "b", "c"], None),  # un texte de plus
        ("q", ["aa", "b"], {"model": "m", "dtype": "float32"}),  # autre describe()
    ],
)
def test_reranker_cache_misses_when_question_texts_order_or_describe_differ(
    tmp_path, question, texts, description
):
    from src.retrieval.cache import CachedReranker

    cache = DiskCache(tmp_path)
    CachedReranker(InnerReranker(), cache).rerank("q", ["aa", "b"])
    inner = InnerReranker(description=description)
    other = CachedReranker(inner, cache)
    other.rerank(question, texts)
    assert (other.source, len(inner.calls)) == ("model", 1)


# Constat d'audit 4 : un autre `code_version` (le calcul des scores a changé) -> entrée absente
def test_reranker_cache_misses_when_the_code_version_differs(tmp_path):
    from src.retrieval.cache import CachedReranker

    cache = DiskCache(tmp_path)
    old = {"model": "m", "dtype": "float16", "code_version": 1}
    CachedReranker(InnerReranker(description=old), cache).rerank("q", ["aa", "b"])
    same = InnerReranker(description=old)
    assert CachedReranker(same, cache).rerank("q", ["aa", "b"]) and same.calls == []
    inner = InnerReranker(description={**old, "code_version": 2})
    other = CachedReranker(inner, cache)
    other.rerank("q", ["aa", "b"])
    assert (other.source, len(inner.calls)) == ("model", 1)


# Point 8 : tout ou rien, les N textes recalculés en un seul appel
def test_a_changed_pool_is_rescored_in_one_call_over_all_the_texts_not_only_the_new_one(tmp_path):
    from src.retrieval.cache import CachedReranker

    cache = DiskCache(tmp_path)
    CachedReranker(InnerReranker(), cache).rerank("q", ["aa", "b"])
    inner = InnerReranker()
    CachedReranker(inner, cache).rerank("q", ["aa", "b", "c"])  # « aa » et « b » étaient connus
    assert inner.calls == [("q", ["aa", "b", "c"])]


# Point 2 (brique) : le déchargement passe par keep_alive: 0
def test_unload_ollama_asks_the_model_to_leave_memory_with_keep_alive_zero():
    from src.retrieval.cache import unload_ollama

    class FakeClient:
        def __init__(self):
            self.calls = []

        def embed(self, **kwargs):
            self.calls.append(kwargs)

    client = FakeClient()
    unload_ollama("bge-m3", client)
    assert client.calls == [{"model": "bge-m3", "input": [], "keep_alive": 0}]


# Point 12 : cache/ est ignoré par git
def test_the_cache_directory_is_ignored_by_git():
    import subprocess
    from pathlib import Path

    root = Path(__file__).parent.parent
    result = subprocess.run(
        ["git", "check-ignore", "cache/abc.json"], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, "cache/ doit figurer dans .gitignore"
