"""Tests du pipeline de recherche (`src/retrieval/pipeline.py`, ticket 02 de la phase 2).

Les composants sont factices : la recherche dense renvoie des chunks à scores connus.
"""
import pytest

from src.retrieval.pipeline import Pipeline


def dense_chunk(chunk_id, score, texte_id="LBC-01", articles=(2,), parties=("dispositif",)):
    return {
        "chunk_id": chunk_id, "score": score, "texte_id": texte_id,
        "articles": list(articles), "parties": list(parties), "start": 10, "end": 20,
        "texte": f"texte de {chunk_id}",
    }  # fmt: skip


def fake_dense(question, k):
    """Trois chunks du meilleur au moins bon, comme tout composant de recherche."""
    chunks = [dense_chunk("c-top", 0.9), dense_chunk("c-mid", 0.5), dense_chunk("c-low", 0.2)]
    return chunks[:k]


CONFIG = {"retrievers": ["dense"], "fusion": "none", "reranker": "none", "k": 10}


# 1. Chaque candidat garde ses métadonnées, ses scores et ses rangs par étape
def test_each_candidate_carries_ids_metadata_and_per_stage_score_and_rank():
    pipeline = Pipeline.from_config(CONFIG, {"dense": fake_dense})
    candidates = pipeline("question", 10)
    assert [c["chunk_id"] for c in candidates] == ["c-top", "c-mid", "c-low"]
    top = candidates[0]
    assert top["unit_id"] == "c-top"  # égal au chunk_id tant qu'il n'y a pas de disposition
    assert (top["texte_id"], top["articles"], top["parties"]) == ("LBC-01", [2], ["dispositif"])
    assert top["scores"] == {"dense": 0.9}
    assert [c["ranks"] for c in candidates] == [{"dense": 1}, {"dense": 2}, {"dense": 3}]
    assert (top["score"], top["start"], top["end"]) == (0.9, 10, 20)  # champs de la phase 1


def test_candidate_keeps_the_unit_id_of_a_disposition_chunk_distinct_from_its_chunk_id():
    def dispositions(question, k):
        chunk = dense_chunk("LBC-03:art-12#1", 0.9, texte_id="LBC-03", articles=(12,))
        return [{**chunk, "unit_id": "LBC-03:art-12"}]

    (candidate,) = Pipeline.from_config(CONFIG, {"dense": dispositions})("question", 10)
    assert (candidate["chunk_id"], candidate["unit_id"]) == ("LBC-03:art-12#1", "LBC-03:art-12")


# 2. Une étape absente de la configuration n'apparaît pas ; une étape inconnue ou non
#    disponible est une erreur claire, jamais ignorée
def test_stage_missing_from_config_is_absent_from_scores_even_if_a_component_is_injected():
    components = {"dense": fake_dense, "bm25": fake_dense}  # bm25 injecté mais pas configuré
    candidates = Pipeline.from_config(CONFIG, components)("question", 10)
    assert all(set(c["scores"]) == {"dense"} == set(c["ranks"]) for c in candidates)


# 3. Le pipeline expose les candidats et la durée de chaque étape (pour la trace)
def test_run_exposes_each_stage_with_its_candidates_and_duration():
    ticks = iter([1.0, 1.25])  # horloge injectée : l'étape dense dure 0,25 s
    pipeline = Pipeline.from_config(CONFIG, {"dense": fake_dense}, clock=lambda: next(ticks))
    result = pipeline.run("question", 2)
    (stage,) = result["stages"]
    assert stage["name"] == "dense"
    assert stage["duration_ms"] == 250
    assert [c["chunk_id"] for c in stage["candidates"]] == ["c-top", "c-mid"]  # k = 2
    assert result["candidates"] == stage["candidates"]  # une seule étape : sa sortie est la finale


@pytest.mark.parametrize(
    "change",
    [
        {"retrievers": ["absent"]},  # aucun composant injecté sous ce nom
        {"retrievers": ["dense", "inconnu"]},
        {"retrievers": ["dense", "bm25"]},  # deux retrievers : demande la fusion (ticket 07)
        {"retrievers": []},
        {"fusion": "rrf"},  # fusion pas encore disponible (ticket 07)
        {"reranker": "bge-reranker-v2-m3"},  # reranker pas encore disponible (ticket 08)
    ],
)
def test_unknown_or_unavailable_stage_is_refused(change):
    with pytest.raises(ValueError, match="étape"):
        Pipeline.from_config({**CONFIG, **change}, {"dense": fake_dense, "bm25": fake_dense})


def test_several_retrievers_are_refused_with_a_message_naming_the_missing_fusion():
    with pytest.raises(ValueError, match="fusion.*ticket 07"):
        Pipeline.from_config(
            {**CONFIG, "retrievers": ["dense", "bm25"]}, {"dense": fake_dense, "bm25": fake_dense}
        )


def test_null_fusion_and_reranker_mean_none():
    config = {**CONFIG, "fusion": None, "reranker": None}
    assert Pipeline.from_config(config, {"dense": fake_dense})("question", 3)


# 5. Le nom de l'étape vient de la configuration, pas du code ; égalité de score : ordre du composant
def test_a_lone_bm25_retriever_is_named_bm25_in_scores_and_ranks():
    config = {**CONFIG, "retrievers": ["bm25"]}
    pipeline = Pipeline.from_config(config, {"bm25": fake_dense})
    candidates = pipeline("question", 10)
    assert [c["scores"] for c in candidates] == [{"bm25": 0.9}, {"bm25": 0.5}, {"bm25": 0.2}]
    assert [c["ranks"] for c in candidates] == [{"bm25": 1}, {"bm25": 2}, {"bm25": 3}]
    assert [s["name"] for s in pipeline.run("question")["stages"]] == ["bm25"]


def test_equal_scores_keep_the_order_given_by_the_component():
    def ties(question, k):
        return [dense_chunk("first", 0.5), dense_chunk("second", 0.5), dense_chunk("third", 0.5)]

    candidates = Pipeline.from_config(CONFIG, {"dense": ties})("question", 10)
    assert [c["chunk_id"] for c in candidates] == ["first", "second", "third"]


# Ticket 07, point 6. Deux recherches fusionnées par RRF : chaque candidat garde tout
def fake_bm25(question, k):
    chunks = [dense_chunk("c-mid", 7.0), dense_chunk("c-bm25-only", 3.0)]
    return chunks[:k]


HYBRID = {
    "retrievers": ["dense", "bm25"], "fusion": "rrf", "rrf_k": 60, "depth": 50,
    "reranker": "none",
}
COMPONENTS = {"dense": fake_dense, "bm25": fake_bm25}


def test_fused_candidates_carry_scores_and_ranks_of_dense_bm25_and_fused_with_none_when_missing():
    pipeline = Pipeline.from_config(HYBRID, COMPONENTS, k=10)
    candidates = pipeline("question")
    # dense : top, mid, low ; bm25 : mid, bm25-only. mid : 1/62 + 1/61 ; top : 1/61 ;
    # bm25-only : 1/62 ; low : 1/63.
    assert [c["chunk_id"] for c in candidates] == ["c-mid", "c-top", "c-bm25-only", "c-low"]
    by_id = {c["chunk_id"]: c for c in candidates}
    mid, top, bm25_only = by_id["c-mid"], by_id["c-top"], by_id["c-bm25-only"]
    assert mid["scores"] == {"dense": 0.5, "bm25": 7.0, "fused": pytest.approx(1 / 62 + 1 / 61)}
    assert mid["ranks"] == {"dense": 2, "bm25": 1, "fused": 1}
    assert top["scores"] == {"dense": 0.9, "bm25": None, "fused": pytest.approx(1 / 61)}
    assert top["ranks"] == {"dense": 1, "bm25": None, "fused": 2}
    assert bm25_only["scores"]["dense"] is None and bm25_only["ranks"]["dense"] is None
    assert bm25_only["ranks"]["bm25"] == 2
    assert mid["score"] == pytest.approx(1 / 62 + 1 / 61)  # `score` : celui de la dernière étape


def test_hybrid_run_lists_the_three_stages_with_their_duration_and_keeps_k_after_fusion():
    ticks = iter(range(0, 100))  # chaque étape lit l'horloge deux fois : 1 s
    pipeline = Pipeline.from_config(HYBRID, COMPONENTS, clock=lambda: next(ticks), k=2)
    result = pipeline.run("question")
    assert [s["name"] for s in result["stages"]] == ["dense", "bm25", "fused"]
    assert all(s["duration_ms"] == 1000 for s in result["stages"])
    assert [c["chunk_id"] for c in result["stages"][0]["candidates"]] == ["c-top", "c-mid", "c-low"]
    assert [c["chunk_id"] for c in result["candidates"]] == ["c-mid", "c-top"]  # k = 2
    assert result["candidates"] == result["stages"][2]["candidates"]


def test_each_search_returns_depth_candidates_before_fusion():
    asked = []

    def spy(question, k):
        asked.append(k)
        return fake_dense(question, k)

    Pipeline.from_config({**HYBRID, "depth": 7}, {"dense": spy, "bm25": spy}, k=3)("question")
    assert asked == [7, 7]


def test_stage_not_in_the_config_has_no_key_in_the_fused_candidates():
    config = {**HYBRID, "retrievers": ["bm25", "dense"]}
    components = {**COMPONENTS, "other": fake_dense}  # injecté mais pas configuré
    (first, *_) = Pipeline.from_config(config, components)("question")
    assert set(first["scores"]) == set(first["ranks"]) == {"dense", "bm25", "fused"}


# Ticket 07, point 7. Refus : deux recherches sans fusion, fusion inconnue, reranker
def test_two_retrievers_without_fusion_are_refused():
    with pytest.raises(ValueError, match="fusion"):
        Pipeline.from_config({**HYBRID, "fusion": "none"}, COMPONENTS)


def test_unknown_fusion_is_refused():
    with pytest.raises(ValueError, match="fusion.*inconnue"):
        Pipeline.from_config({**HYBRID, "fusion": "weighted"}, COMPONENTS)


def test_reranker_stays_refused_with_the_hybrid_pipeline():
    with pytest.raises(ValueError, match="reranker"):
        Pipeline.from_config({**HYBRID, "reranker": "bge-reranker-v2-m3"}, COMPONENTS)


def test_rrf_k_of_the_config_reaches_the_fusion():
    def dense(question, k):
        return [dense_chunk("A", 1.0), dense_chunk("Z", 0.9), dense_chunk("B", 0.8)]

    def bm25(question, k):
        return [dense_chunk("Y", 5.0), dense_chunk("W", 4.0), dense_chunk("B", 3.0)]

    components = {"dense": dense, "bm25": bm25}
    # B : 2/(k + 3) ; A : 1/(k + 1). k = 60 : B d'abord ; k = 0 : A d'abord.
    first = lambda config: Pipeline.from_config(config, components)("q")[0]["chunk_id"]  # noqa: E731
    assert first({**HYBRID, "rrf_k": 60}) == "B"
    assert first({**HYBRID, "rrf_k": 0}) == "A"


# Ticket 08 (phase 2). Reranker factice : score = nombre de mots de la question présents dans le texte
class FakeReranker:
    """Cross-encodeur factice : un score par texte, dans l'ordre reçu."""

    def __init__(self, truncated=0):
        self.calls = []
        self.truncated = truncated  # candidats tronqués lors du dernier appel

    def rerank(self, question, texts):
        self.calls.append((question, list(texts)))
        words = set(question.lower().split())
        return [float(len(words & set(text.lower().split()))) for text in texts]


def reranked_config(**change):
    return {**CONFIG, "reranker": "fake-reranker", "rerank_depth": 3, "k": 2, **change}


# Point 1. Le reranker est un composant injecté par nom
def test_from_config_accepts_a_reranker_given_in_the_components():
    components = {"dense": fake_dense, "fake-reranker": FakeReranker()}
    assert Pipeline.from_config(reranked_config(), components)("question", 3)


@pytest.mark.parametrize(
    "config, message",
    [
        (reranked_config(reranker="inconnu"), "reranker 'inconnu' inconnue"),
        (reranked_config(rerank_depth=1), r"rerank_depth \(1\) < k \(2\)"),
        (reranked_config(rerank_depth=None), "rerank_depth.*entier"),
        (reranked_config(rerank_depth="50"), "rerank_depth.*entier"),
        (reranked_config(rerank_depth=True), "rerank_depth.*entier"),
    ],
)
def test_unknown_reranker_or_invalid_depth_is_refused_with_its_own_message(config, message):
    components = {"dense": fake_dense, "fake-reranker": FakeReranker()}
    with pytest.raises(ValueError, match=message):
        Pipeline.from_config(config, components)


# Point 2. N (rerank_depth) vient de la config, 50 par défaut
@pytest.mark.parametrize("change, expected", [({"rerank_depth": 7}, 7), ({}, 50)])
def test_dense_search_is_asked_for_rerank_depth_candidates(change, expected):
    asked = []

    def spy(question, k):
        asked.append(k)
        return fake_dense(question, k)

    config = reranked_config(**change)
    if not change:  # clé absente : valeur par défaut
        del config["rerank_depth"]
    Pipeline.from_config(config, {"dense": spy, "fake-reranker": FakeReranker()})("question")
    assert asked == [expected]


# Point 3. Le reranker reçoit la question et le texte de chaque candidat ; il rend les k meilleurs
def dense_with_words(question, k):
    """Le chunk le moins bien classé par le dense est celui qui partage le plus de mots."""
    chunks = [
        {**dense_chunk("c-top", 0.9), "texte": "rien en commun"},
        {**dense_chunk("c-mid", 0.5), "texte": "declaration de soupcon"},
        {**dense_chunk("c-low", 0.2), "texte": "declaration de soupcon a la centif"},
    ]
    return chunks[:k]


def test_reranker_receives_question_and_texts_and_pipeline_keeps_the_k_best_by_rerank_score():
    reranker = FakeReranker()
    components = {"dense": dense_with_words, "fake-reranker": reranker}
    pipeline = Pipeline.from_config(reranked_config(), components)
    candidates = pipeline("declaration de soupcon a la centif", 2)
    assert reranker.calls == [(
        "declaration de soupcon a la centif",
        ["rien en commun", "declaration de soupcon", "declaration de soupcon a la centif"],
    )]  # fmt: skip
    assert [c["chunk_id"] for c in candidates] == ["c-low", "c-mid"]  # k = 2, score rerank décroissant


# Point 4. Chaque candidat garde scores.dense et ranks.dense, et gagne scores.rerank et ranks.rerank
def test_reranked_candidates_keep_dense_score_and_rank_and_gain_rerank_score_and_rank():
    components = {"dense": dense_with_words, "fake-reranker": FakeReranker()}
    pipeline = Pipeline.from_config(reranked_config(), components)
    candidates = pipeline("declaration de soupcon a la centif", 3)
    by_id = {c["chunk_id"]: c for c in candidates}
    # mots communs avec la question : c-low 6, c-mid 3, c-top 0
    assert by_id["c-low"]["scores"] == {"dense": 0.2, "rerank": 6.0}
    assert by_id["c-low"]["ranks"] == {"dense": 3, "rerank": 1}
    assert by_id["c-mid"]["ranks"] == {"dense": 2, "rerank": 2}
    assert by_id["c-top"]["scores"] == {"dense": 0.9, "rerank": 0.0}
    assert by_id["c-top"]["ranks"] == {"dense": 1, "rerank": 3}
    assert by_id["c-low"]["score"] == 6.0  # `score` : celui de la dernière étape


# Point 5. Deux étapes dans la trace, dense (N candidats) et rerank (k), chacune avec sa durée
def test_reranked_run_lists_dense_with_n_candidates_then_rerank_with_k_each_with_its_duration():
    ticks = iter([0.0, 0.5, 1.0, 1.75])  # dense : 0,5 s ; rerank : 0,75 s
    components = {"dense": fake_dense, "fake-reranker": FakeReranker()}
    pipeline = Pipeline.from_config(reranked_config(), components, clock=lambda: next(ticks))
    result = pipeline.run("question", 2)
    dense, rerank = result["stages"]
    assert (dense["name"], dense["duration_ms"], len(dense["candidates"])) == ("dense", 500, 3)
    assert (rerank["name"], rerank["duration_ms"], len(rerank["candidates"])) == ("rerank", 750, 2)
    assert result["candidates"] == rerank["candidates"]
    assert all(set(c["scores"]) == {"dense"} for c in dense["candidates"])  # dense non modifié


# Point 6. À score rerank égal, l'ordre dense est conservé
def test_equal_rerank_scores_keep_the_dense_order():
    class Constant:
        truncated = 0

        def rerank(self, question, texts):
            return [1.0] * len(texts)

    components = {"dense": fake_dense, "fake-reranker": Constant()}
    candidates = Pipeline.from_config(reranked_config(), components)("question", 3)
    assert [c["chunk_id"] for c in candidates] == ["c-top", "c-mid", "c-low"]
    assert [c["ranks"]["rerank"] for c in candidates] == [1, 2, 3]


# Point 7. Reranker combiné à une fusion : refusé (D-018)
def test_reranker_combined_with_a_fusion_is_refused():
    components = {**COMPONENTS, "fake-reranker": FakeReranker()}
    with pytest.raises(ValueError, match="reranker.*fusion"):
        Pipeline.from_config({**HYBRID, "reranker": "fake-reranker"}, components)


# Point 11. L'étape rerank porte le nombre de candidats tronqués du reranker
def test_rerank_stage_reports_the_number_of_truncated_candidates():
    components = {"dense": fake_dense, "fake-reranker": FakeReranker(truncated=2)}
    result = Pipeline.from_config(reranked_config(), components).run("question", 2)
    dense, rerank = result["stages"]
    assert rerank["truncated"] == 2
    assert "truncated" not in dense


# Ticket 08b, point 9. L'étape rerank dit d'où viennent ses scores : le modèle ou le cache
def test_rerank_stage_reports_the_source_of_the_scores_model_by_default_or_the_rerankers_own():
    plain = {"dense": fake_dense, "fake-reranker": FakeReranker()}
    stage = Pipeline.from_config(reranked_config(), plain).run("question", 2)["stages"][1]
    assert stage["source"] == "model"
    cached_reranker = FakeReranker()
    cached_reranker.source = "cache"
    cached = {"dense": fake_dense, "fake-reranker": cached_reranker}
    stage = Pipeline.from_config(reranked_config(), cached).run("question", 2)["stages"][1]
    assert stage["source"] == "cache"
