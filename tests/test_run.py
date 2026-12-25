"""Tests du lancement d'un run d'évaluation (`src/eval/run.py`, ticket 04).

La recherche est factice : chaque test fabrique les chunks que « la recherche » renvoie.
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.eval.questions import load_questions, parse_expected
from src.eval import run
from src.retrieval.bm25 import tokenization_config
from src.retrieval.index import build_corpus_index
from src.ingest.cleaning import rules_sha
from src.eval.run import (
    build_config,
    chunk_pairs,
    config_sha,
    corpus_hashes,
    diff_config,
    evaluate,
    git_state,
    inventory_ids,
    load_article_spans,
    sha256_file,
    shared_chars,
    tesseract_version,
    write_run,
)

CHUNKING = {"strategy": "fixed", "size": 1000, "overlap": 200}
QUESTIONS = Path(__file__).parent.parent / "eval" / "questions.csv"


def make_chunk(chunk_id, texte_id, articles, score=1.0, parties=("dispositif",), start=0, end=10):
    return {
        "chunk_id": chunk_id,
        "score": score,
        "texte_id": texte_id,
        "articles": list(articles),
        "parties": list(parties),
        "start": start,
        "end": end,
    }


# 4. Un chunk devient des couples (texte, article), jamais confondus entre textes
def test_chunk_pairs_combines_text_and_articles():
    chunk = make_chunk("c1", "LBC-01", [2, 29])
    assert chunk_pairs(chunk) == {("LBC-01", 2), ("LBC-01", 29)}


def test_chunk_of_another_text_does_not_match_same_article_number():
    chunk = make_chunk("c2", "LBC-03", [2])
    assert ("LBC-01", 2) not in chunk_pairs(chunk)


def make_question(qid, attendus, type_question="simple", difficulte="facile"):
    return {
        "id": qid,
        "question": f"question {qid}",
        "attendus": attendus,
        "type_question": type_question,
        "difficulte": difficulte,
    }


# Intervalles d'articles fabriqués (en vrai : issus de `locate_parts`)
SPANS = {
    ("LBC-01", 2): (0, 1000),
    ("LBC-01", 3): (1000, 2000),
    ("LBC-02", 6): (0, 1000),
}


def fake_search(placements):
    """Recherche factice : `placements[question][rang] = chunk` ; les autres rangs = bruit."""

    def search(question, k):
        chunks = []
        for rank in range(1, k + 1):
            chunk = placements.get(question, {}).get(rank)
            chunks.append(chunk or make_chunk(f"noise{rank}", "LBC-06", [99], score=1 / rank))
        return chunks

    return search


# 5. recall@5, recall@10 et MRR calculés à la main ; le refus est exclu des moyennes
def test_global_metrics_match_hand_computation_and_exclude_refusals():
    questions = [
        make_question("QA", "LBC-01:2"),
        make_question("QB", "LBC-01:2 ; LBC-01:3"),
        make_question("QC", "LBC-02:6"),
        make_question("QR", "", type_question="refus"),
    ]
    search = fake_search(
        {
            "question QA": {1: make_chunk("a", "LBC-01", [2])},
            "question QB": {6: make_chunk("b1", "LBC-01", [3]), 8: make_chunk("b2", "LBC-01", [2])},
        }
    )
    result = evaluate(questions, search, article_spans=SPANS)
    # QA : r5 = 1, r10 = 1, rr = 1 ; QB : r5 = 0, r10 = 1, rr = 1/6 ; QC : 0, 0, 0
    g = result["metrics"]["global"]
    assert g["recall@5"] == pytest.approx(1 / 3)
    assert g["recall@10"] == pytest.approx(2 / 3)
    assert g["mrr"] == pytest.approx((1 + 1 / 6) / 3)
    assert g["n"] == 3


# 6. Effectifs sur le vrai jeu de test (refus absent des métriques)
def test_counts_per_type_and_difficulty_on_real_questions():
    questions = load_questions(QUESTIONS)
    spans = {pair: (0, 1000) for q in questions for pair in parse_expected(q["attendus"])}
    metrics = evaluate(questions, fake_search({}), article_spans=spans)["metrics"]
    assert {t: m["n"] for t, m in metrics["by_type"].items()} == {
        "simple": 9,
        "synonyme": 6,
        "multi-textes": 5,
        "version": 5,
        "piège": 2,
        "renvoi": 1,
    }
    assert {d: m["n"] for d, m in metrics["by_difficulty"].items()} == {
        "facile": 7,
        "moyenne": 13,
        "difficile": 8,
    }
    assert metrics["n_questions"] == 30
    assert metrics["n_scored"] == 28


# 8. Caractères partagés entre un chunk et un article du même texte
def test_shared_chars_is_the_overlap_of_chunk_and_article_intervals():
    chunk = make_chunk("c", "LBC-01", [2], start=900, end=1900)
    assert shared_chars(chunk, "LBC-01", (1800, 5000)) == 100


def test_shared_chars_is_zero_for_disjoint_intervals():
    chunk = make_chunk("c", "LBC-01", [2], start=0, end=1000)
    assert shared_chars(chunk, "LBC-01", (1000, 5000)) == 0


def test_shared_chars_is_zero_for_a_chunk_of_another_text():
    chunk = make_chunk("c", "LBC-03", [2], start=1800, end=2800)
    assert shared_chars(chunk, "LBC-01", (1800, 5000)) == 0


# 9. Indulgences : articles « trouvés » sur un simple bord, places prises hors dispositif
def test_indulgences_count_thin_hits_and_non_dispositif_slots():
    questions = [
        make_question("Q1", "LBC-01:2 ; LBC-01:3"),
        make_question("Q2", "LBC-01:2"),
        make_question("Q3", "LBC-02:6"),  # jamais trouvé : ne doit pas compter dans thin_hits
        make_question("QR", "", type_question="refus"),  # refus : places hors dispositif ignorées
    ]
    search = fake_search(
        {
            "question QR": {1: make_chunk("qr", "LBC-01", [], parties=["préambule"])},
            "question Q1": {
                1: make_chunk("q1a", "LBC-01", [2], start=950, end=1050),  # 50 car. avec l'art. 2
                3: make_chunk("q1b", "LBC-01", [2], start=0, end=800),  # 800 car. : art. 2 solide
                2: make_chunk("q1c", "LBC-01", [3], start=1000, end=1500),  # 500 car.
                4: make_chunk("q1d", "LBC-01", [], parties=["préambule"], start=0, end=10),
            },
            "question Q2": {
                1: make_chunk("q2a", "LBC-01", [2], start=950, end=1050),  # 50 car. : indulgent
                5: make_chunk("q2b", "LBC-01", [], parties=["annexe"], start=0, end=10),
                6: make_chunk("q2c", "LBC-01", [], parties=["préambule", "dispositif"]),
            },
        }
    )
    metrics = evaluate(questions, search, article_spans=SPANS)["metrics"]
    # Q1 : art. 2 a un chunk à 800 car. (pas indulgent), art. 3 à 500 car. ; Q2 : art. 2 à 50 car.
    assert metrics["indulgences"] == {
        "thin_hits": 1,
        "thin_hit_chars": 100,
        "non_dispositif_slots": 2,
    }


def small_run(tmp_path, name="run"):
    """Un run sur trois questions : trouvée au rang 2, jamais trouvée, refus."""
    questions = [
        make_question("QA", "LBC-01:2 ; LBC-01:3"),
        make_question("QC", "LBC-02:6", type_question="synonyme", difficulte="moyenne"),
        make_question("QR", "", type_question="refus"),
    ]
    search = fake_search(
        {"question QA": {2: make_chunk("a", "LBC-01", [2], score=0.8, start=100, end=600)}}
    )
    run_dir = tmp_path / name
    ticks = iter(range(1000))  # horloge déterministe : chaque recherche dure 0,5 s
    write_run(run_dir, {"run_id": name}, questions, search, SPANS, clock=lambda: next(ticks) / 2)
    return run_dir


# 7a. per_question.csv : colonnes exactes, rang vide si rien trouvé, refus à scores vides
def test_per_question_csv_has_exact_columns_and_rows(tmp_path):
    run_dir = small_run(tmp_path)
    with open(run_dir / "per_question.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == [
        "id", "type_question", "difficulte", "attendus",
        "trouves@10", "recall@5", "recall@10", "first_hit_rank", "first_losing_stage",
    ]  # fmt: skip
    qa, qc, qr = rows
    assert (qa["trouves@10"], qa["recall@5"], qa["recall@10"], qa["first_hit_rank"]) == (
        "LBC-01:2", "0.5", "0.5", "2",
    )  # fmt: skip
    assert (qc["trouves@10"], qc["recall@10"], qc["first_hit_rank"]) == ("", "0.0", "")
    assert (qr["attendus"], qr["recall@5"], qr["recall@10"], qr["first_hit_rank"]) == ("", "", "", "")


# 7b. metrics.json : global, par type, par difficulté, toujours avec n
def test_metrics_json_has_global_by_type_by_difficulty_with_n(tmp_path):
    run_dir = small_run(tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["global"]["n"] == 2
    assert metrics["by_type"]["synonyme"]["n"] == 1
    assert metrics["by_difficulty"]["moyenne"]["n"] == 1
    assert "refus" not in metrics["by_type"]


# Ticket 02 (phase 2), point 5. Première étape dont le top 10 perd un couple attendu
class TwoStageSearch:
    """Deux étapes factices : A garde LBC-01:2 et LBC-01:3 ; B perd LBC-01:2 sur Q1 seulement."""

    def run(self, question, k):
        def candidate(chunk, name, rank):
            return {**chunk, "unit_id": chunk["chunk_id"],
                    "scores": {name: chunk["score"]}, "ranks": {name: rank}}  # fmt: skip

        chunks = [make_chunk("x2", "LBC-01", [2]), make_chunk("x3", "LBC-01", [3])]
        both = [candidate(c, "A", r) for r, c in enumerate(chunks, 1)]
        lost = [candidate(c, "B", r) for r, c in enumerate(chunks[1:] if question == "question Q1" else chunks, 1)]
        stages = [
            {"name": "A", "candidates": both, "duration_ms": 1.0},
            {"name": "B", "candidates": lost, "duration_ms": 1.0},
        ]
        return {"candidates": lost, "stages": stages}


def test_first_losing_stage_names_the_first_stage_that_drops_an_expected_pair():
    questions = [
        make_question("Q1", "LBC-01:2 ; LBC-01:3"),
        make_question("Q2", "LBC-01:2 ; LBC-01:3"),
        make_question("QR", "", type_question="refus"),
    ]
    rows = evaluate(questions, TwoStageSearch(), SPANS)["rows"]
    assert [r["first_losing_stage"] for r in rows] == ["B", "", ""]  # tout trouvé, ou refus


# Ticket 07 (phase 2), point 8. Trois étapes : dense, bm25, fused
class HybridSearch:
    """Trois étapes factices ; `found[question] = (dense, bm25, fused)` : articles de LBC-01 trouvés."""

    def __init__(self, found):
        self.found = found

    def run(self, question, k):
        stages = []
        for name, articles in zip(("dense", "bm25", "fused"), self.found[question]):
            candidates = [
                {**make_chunk(f"{name}-{a}", "LBC-01", [a]), "unit_id": f"{name}-{a}",
                 "scores": {name: 1.0}, "ranks": {name: rank}}  # fmt: skip
                for rank, a in enumerate(articles, 1)
            ]
            stages.append({"name": name, "candidates": candidates, "duration_ms": 1.0})
        return {"candidates": stages[-1]["candidates"], "stages": stages}


def test_by_stage_has_dense_bm25_and_fused_with_their_own_metrics():
    questions = [make_question("Q1", "LBC-01:2 ; LBC-01:3")]
    search = HybridSearch({"question Q1": ([2], [2, 3], [3, 2])})
    by_stage = evaluate(questions, search, SPANS)["metrics"]["by_stage"]
    assert set(by_stage) == {"dense", "bm25", "fused"}
    assert by_stage["dense"] == {"n": 1, "recall@5": 0.5, "recall@10": 0.5, "mrr": 1.0}
    assert by_stage["bm25"] == {"n": 1, "recall@5": 1.0, "recall@10": 1.0, "mrr": 1.0}
    assert by_stage["fused"] == {"n": 1, "recall@5": 1.0, "recall@10": 1.0, "mrr": 1.0}


def test_first_losing_stage_with_a_fusion_is_retrievers_when_no_search_finds_the_article():
    search = HybridSearch({
        "question Q1": ([2], [2], [2]),  # personne ne trouve l'article 3
        "question Q2": ([2], [3], [2]),  # l'union trouve tout, la fusion perd l'article 3
        "question Q3": ([2], [3], [2, 3]),  # la fusion garde tout
    })
    questions = [make_question(f"Q{i}", "LBC-01:2 ; LBC-01:3") for i in (1, 2, 3)]
    rows = evaluate(questions, search, SPANS)["rows"]
    assert [r["first_losing_stage"] for r in rows] == ["retrievers", "fused", ""]


def test_first_losing_stage_is_empty_when_the_fusion_recovers_what_no_top_ten_held():
    # Un chunk classé 12e dans les deux listes remonte dans le top 10 fusionné : rien n'est perdu.
    search = HybridSearch({"question Q1": ([2], [2], [2, 3])})
    questions = [make_question("Q1", "LBC-01:2 ; LBC-01:3")]
    assert evaluate(questions, search, SPANS)["rows"][0]["first_losing_stage"] == ""


def test_first_losing_stage_is_fused_when_the_fusion_drops_a_pair_that_a_search_held():
    # Attendus {2, 3} : union des recherches = {2}, fusion = {3} : le 2 était tenu, la fusion le perd.
    search = HybridSearch({"question Q1": ([2], [2], [3])})
    questions = [make_question("Q1", "LBC-01:2 ; LBC-01:3")]
    assert evaluate(questions, search, SPANS)["rows"][0]["first_losing_stage"] == "fused"


# Ticket 08 (phase 2), audit : étapes en série dense (réservoir de N) puis rerank
class RerankSearch:
    """`dense` rend `dense_articles` (réservoir, au-delà du top 10) ; `rerank` rend `reranked`."""

    def __init__(self, dense_articles, reranked):
        self.dense_articles, self.reranked = dense_articles, reranked

    def run(self, question, k):
        def stage(name, articles):
            candidates = [
                {**make_chunk(f"{name}-{a}", "LBC-01", [a]), "unit_id": f"{name}-{a}",
                 "scores": {name: 1.0}, "ranks": {name: rank}}  # fmt: skip
                for rank, a in enumerate(articles, 1)
            ]
            return {"name": name, "candidates": candidates, "duration_ms": 1.0}

        stages = [stage("dense", self.dense_articles), stage("rerank", self.reranked)]
        return {"candidates": stages[-1]["candidates"], "stages": stages}


def first_losing_with_rerank(dense_articles, reranked):
    questions = [make_question("Q1", "LBC-01:2 ; LBC-01:3")]
    rows = evaluate(questions, RerankSearch(dense_articles, reranked), SPANS)["rows"]
    return rows[0]["first_losing_stage"]


def test_first_losing_stage_is_empty_when_the_reranker_recovers_what_the_dense_top_ten_missed():
    # L'article 3 est 12e du dense (hors top 10, dans le réservoir) ; le reranker le remonte.
    dense = [100 + i for i in range(10)] + [2, 3]
    assert first_losing_with_rerank(dense, [2, 3]) == ""


def test_first_losing_stage_is_rerank_when_the_reranker_leaves_out_a_pair_the_reservoir_held():
    dense = [2] + [100 + i for i in range(10)] + [3]  # l'article 3 : 12e, dans le réservoir
    assert first_losing_with_rerank(dense, [2] + [100 + i for i in range(9)]) == "rerank"


def test_first_losing_stage_is_dense_when_the_reservoir_never_held_the_pair():
    assert first_losing_with_rerank([2], [2]) == "dense"


def test_a_plain_search_function_becomes_one_stage_named_after_the_retrieval_type(tmp_path):
    questions = [make_question("Q1", "LBC-01:2")]
    config = {"run_id": "r", "retrieval": {"type": "fake", "k": 10}}
    run_dir = tmp_path / "plain"
    write_run(run_dir, config, questions, fake_search({}), SPANS)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["by_stage"]) == {"fake"}
    trace = json.loads((run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (stage,) = trace["stages"]
    assert stage["name"] == "fake"
    assert stage["duration_ms"] >= 0  # jamais nul : la durée est mesurée par le pipeline
    assert stage["candidates"][0]["scores"] == {"fake": 1.0}  # noise1 : score 1/1
    assert stage["candidates"][0]["ranks"] == {"fake": 1}


def test_by_stage_scores_each_stage_on_its_own_candidates_not_on_the_final_list():
    questions = [make_question("Q1", "LBC-01:2 ; LBC-01:3"), make_question("Q2", "LBC-01:2 ; LBC-01:3")]
    by_stage = evaluate(questions, TwoStageSearch(), SPANS)["metrics"]["by_stage"]
    assert set(by_stage) == {"A", "B"}
    # A garde les deux articles aux rangs 1 et 2 : recall 1, premier bon chunk au rang 1.
    assert by_stage["A"] == {"n": 2, "recall@5": 1.0, "recall@10": 1.0, "mrr": 1.0}
    # B perd l'article 2 sur Q1 : recall (0,5 + 1) / 2 = 0,75 ; l'article 3 reste au rang 1.
    assert by_stage["B"] == {"n": 2, "recall@5": 0.75, "recall@10": 0.75, "mrr": 1.0}


def test_first_losing_stage_is_dense_when_the_only_stage_loses(tmp_path):
    run_dir = small_run(tmp_path)
    with open(run_dir / "per_question.csv", encoding="utf-8", newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert [rows[q]["first_losing_stage"] for q in ("QA", "QC", "QR")] == ["dense", "dense", ""]


# Ticket 02 (phase 2), point 6. Médiane et P95 (rang le plus proche) de la durée de recherche
def test_search_duration_median_and_p95_use_nearest_rank_over_injected_clock():
    ticks = []
    for ms in range(1, 21):  # la recherche n° i dure i ms : 20 durées de 1 à 20 ms
        ticks += [0.0, ms / 1000]
    clock = iter(ticks).__next__
    questions = [make_question(f"Q{i}", "LBC-01:2") for i in range(20)]
    metrics = evaluate(questions, fake_search({}), SPANS, clock=clock)["metrics"]
    assert metrics["search_ms"]["median"] == pytest.approx(10.5)
    assert metrics["search_ms"]["p95"] == pytest.approx(19)  # rang ⌈0,95 × 20⌉ = 19


# Ticket 02 (phase 2), point 4. Avec la seule étape dense, by_stage vaut global
def test_by_stage_with_only_the_dense_stage_equals_global(tmp_path):
    run_dir = small_run(tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["by_stage"] == {"dense": metrics["global"]}
    assert metrics["by_stage"]["dense"]["recall@10"] == 0.25  # (0,5 + 0) / 2, calculé à la main


# 7c. traces.jsonl : une ligne par question, 10 chunks, caractères partagés par article attendu
def test_traces_jsonl_has_ten_chunks_per_question_with_shared_chars(tmp_path):
    run_dir = small_run(tmp_path)
    lines = (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    traces = [json.loads(line) for line in lines]
    assert [t["id"] for t in traces] == ["QA", "QC", "QR"]  # refus inclus (choix a)
    assert all(len(t["chunks"]) == 10 for t in traces)
    chunk = traces[0]["chunks"][1]  # rang 2 : [100, 600[
    assert set(chunk) == {"chunk_id", "score", "texte_id", "articles", "parties", "shared_chars"}
    assert chunk["chunk_id"] == "a" and chunk["score"] == 0.8
    # art. 2 = [0, 1000[ : 500 car. partagés ; art. 3 = [1000, 2000[ : 0
    assert chunk["shared_chars"] == {"LBC-01:2": 500, "LBC-01:3": 0}
    assert traces[2]["chunks"][0]["shared_chars"] == {}  # refus : aucun article attendu


# Ticket 02 (phase 2), point 7. Trace en version 2 : sur-ensemble de la trace v1
def pipeline_run(tmp_path, name="v2", extra_versions=None, **config_changes):
    """Un run sur un vrai Pipeline (dense factice) : Q1 trouvée au rang 1."""
    from src.retrieval.pipeline import Pipeline

    def dense(question, k):
        return [make_chunk("hit", "LBC-01", [2], score=0.9, start=100, end=600)] + [
            make_chunk(f"n{r}", "LBC-06", [99], score=1 / (r + 1)) for r in range(2, k + 1)
        ]

    pipeline = Pipeline.from_config(
        {"retrievers": ["dense"], "fusion": "none", "reranker": "none", "k": 10}, {"dense": dense}
    )
    config = {
        "run_id": "r", "git_commit": "abc1234", "git_dirty": True,
        "retrieval": {"embedding_model": "bge-m3", "embedding_digest": "dig", "k": 10},
        "questions_sha": "q1", "chunking": {"strategy": "fixed"},
        **config_changes,
    }  # fmt: skip
    versions = {"index_sha": "idx-sha", "inventory_sha": "inv-sha", **(extra_versions or {})}
    run_dir = tmp_path / name
    write_run(run_dir, config, [make_question("Q1", "LBC-01:2")], pipeline, SPANS, versions=versions)
    lines = (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    return config, json.loads(lines[0])


def test_trace_v2_declares_its_version_and_the_versions_of_what_produced_it(tmp_path):
    config, trace = pipeline_run(tmp_path)
    assert trace["schema_version"] == 2
    versions = trace["versions"]
    assert set(versions) == {
        "git_commit", "git_dirty", "index_sha", "inventory_sha", "embedding_model", "embedding_digest",
        "prompt_sha", "config_sha",
    }  # fmt: skip
    assert (versions["git_commit"], versions["git_dirty"]) == ("abc1234", True)
    assert (versions["index_sha"], versions["inventory_sha"]) == ("idx-sha", "inv-sha")
    assert (versions["embedding_model"], versions["embedding_digest"]) == ("bge-m3", "dig")
    assert versions["prompt_sha"] is None  # pas de génération dans ce ticket
    assert len(versions["config_sha"]) == 64


def test_trace_v2_records_the_texts_skipped_by_the_index_when_there_are_some(tmp_path):
    skipped = {"LBC-99": ["manquant : 3 (chercher après l'article 2, p. 1)"]}
    _, trace = pipeline_run(tmp_path, extra_versions={"skipped": skipped})
    assert trace["versions"]["skipped"] == skipped


def test_trace_v2_lists_each_stage_with_scores_ranks_and_duration(tmp_path):
    _, trace = pipeline_run(tmp_path)
    (stage,) = trace["stages"]
    assert stage["name"] == "dense" and stage["duration_ms"] >= 0
    assert len(stage["candidates"]) == 10
    best = stage["candidates"][0]
    assert best == {
        "chunk_id": "hit", "unit_id": "hit", "texte_id": "LBC-01", "articles": [2],
        "scores": {"dense": 0.9}, "ranks": {"dense": 1},
    }  # fmt: skip


def test_trace_v2_keeps_every_field_of_the_v1_trace(tmp_path):
    _, trace = pipeline_run(tmp_path)
    assert trace["id"] == "Q1"
    chunk = trace["chunks"][0]
    assert set(chunk) == {"chunk_id", "score", "texte_id", "articles", "parties", "shared_chars"}
    assert (chunk["chunk_id"], chunk["score"]) == ("hit", 0.9)
    assert chunk["shared_chars"] == {"LBC-01:2": 500}


def test_config_sha_ignores_what_does_not_describe_the_configuration(tmp_path):
    _, first = pipeline_run(tmp_path, "r1")
    _, other = pipeline_run(
        tmp_path, "r2", run_id="autre", date="2030-01-01", hypothesis="autre",
        git_commit="fffffff", git_dirty=False,
    )  # fmt: skip
    assert other["versions"]["config_sha"] == first["versions"]["config_sha"]


def test_config_sha_changes_with_retrieval_k(tmp_path):
    _, first = pipeline_run(tmp_path, "r1")
    changed = {"embedding_model": "bge-m3", "embedding_digest": "dig", "k": 5}
    _, other = pipeline_run(tmp_path, "r2", retrieval=changed)
    assert other["versions"]["config_sha"] != first["versions"]["config_sha"]


def snapshot(directory):
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


# 10. Un run existant n'est jamais écrasé ni modifié
def test_existing_run_dir_is_refused_and_left_untouched(tmp_path):
    run_dir = small_run(tmp_path)
    before = snapshot(run_dir)
    with pytest.raises(FileExistsError):
        write_run(run_dir, {"run_id": "autre"}, [make_question("Q9", "LBC-01:2")], fake_search({}), SPANS)
    assert snapshot(run_dir) == before


# 11. Rejouable : même configuration et même recherche donnent les mêmes résultats
def test_two_runs_with_same_inputs_give_identical_metrics_and_rows(tmp_path):
    first = small_run(tmp_path, "run1")
    second = small_run(tmp_path, "run2")
    for name in ("metrics.json", "per_question.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


# 7d. config.yaml : empreintes, git, Tesseract
def test_sha256_of_a_file_matches_known_value(tmp_path):
    path = tmp_path / "f.txt"
    path.write_bytes(b"abc")  # SHA-256 de « abc » : valeur de référence FIPS 180-2
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_corpus_hashes_only_cover_texts_with_a_pages_file(tmp_path):
    (tmp_path / "LBC-01").mkdir()
    (tmp_path / "LBC-01" / "pages.jsonl").write_bytes(b"abc")
    (tmp_path / "LBC-02").mkdir()  # pas de pages.jsonl
    hashes = corpus_hashes(tmp_path, ["LBC-01", "LBC-02"])
    assert list(hashes) == ["LBC-01"]
    assert hashes["LBC-01"] == sha256_file(tmp_path / "LBC-01" / "pages.jsonl")


def test_git_state_reports_commit_and_dirty_flag(tmp_path):
    def git(*args):
        env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t", "PATH": os.environ["PATH"]}  # fmt: skip
        out = subprocess.run(["git", *args], cwd=tmp_path, env=env, capture_output=True, text=True)
        return out.stdout.strip()

    git("init", "-q")
    (tmp_path / "a.txt").write_text("x")
    git("add", "a.txt")
    git("commit", "-q", "-m", "init")
    commit, dirty = git_state(tmp_path)
    assert commit == git("rev-parse", "--short", "HEAD") and dirty is False
    (tmp_path / "a.txt").write_text("y")
    assert git_state(tmp_path)[1] is True


def test_tesseract_version_reads_the_installed_binary():
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract absent")
    version = tesseract_version()
    assert version.split()[0] == "tesseract"
    assert version.split()[1][0].isdigit()  # ex. « tesseract 5.5.0 »


def test_fake_run_config_has_no_model_and_fake_retrieval(tmp_path):
    questions_file = tmp_path / "q.csv"
    questions_file.write_bytes(b"abc")
    config = build_config(
        run_id="r", questions_path=questions_file, corpus_dir=tmp_path, text_ids=["LBC-01"],
        git=("abc1234", False), tesseract="tesseract 5.0.0", k=10,
        date="2026-11-07", hypothesis="h", chunking=CHUNKING, pymupdf_version="2.1",
        inventory_sha="inv1",
    )  # fmt: skip
    assert config["inventory_sha"] == "inv1"
    assert config["run_id"] == "r"
    assert config["git_commit"] == "abc1234" and config["git_dirty"] is False
    assert config["questions_sha"] == sha256_file(questions_file)
    assert config["corpus_sha"] == {}  # aucun pages.jsonl dans tmp_path
    assert config["extraction"]["ocr"] == "tesseract 5.0.0"
    assert config["retrieval"] == {
        "type": "fake", "embedding_model": None, "embedding_digest": None, "k": 10,
    }  # fmt: skip
    assert config["chunking"] == CHUNKING


# 11. config.yaml suffit à relancer le run : date, hypothèse, chunking réel, version de pymupdf
def test_config_records_date_hypothesis_actual_chunking_and_pymupdf_version(tmp_path):
    questions_file = tmp_path / "q.csv"
    questions_file.write_bytes(b"abc")
    chunking = {"strategy": "fixed", "size": 500, "overlap": 50}
    config = build_config(
        run_id="r", questions_path=questions_file, corpus_dir=tmp_path, text_ids=["LBC-01"],
        git=("abc1234", False), tesseract="tesseract 5.0.0", k=10,
        date="2026-11-07", hypothesis="le dense bat le hasard", chunking=chunking,
        pymupdf_version="2.1", inventory_sha="inv1",
    )  # fmt: skip
    assert config["date"] == "2026-11-07"
    assert config["hypothesis"] == "le dense bat le hasard"
    assert config["chunking"] == chunking  # les paramètres passés, pas des constantes
    assert config["extraction"]["pymupdf"] == "2.1"


def test_dense_run_config_records_model_and_digest(tmp_path):
    questions_file = tmp_path / "q.csv"
    questions_file.write_bytes(b"abc")
    config = build_config(
        run_id="r", questions_path=questions_file, corpus_dir=tmp_path, text_ids=[],
        git=("abc1234", False), tesseract="t", k=10, date="2026-11-07", hypothesis="h",
        chunking=CHUNKING, pymupdf_version="2.1", inventory_sha="inv1",
        embedding_model="bge-m3", embedding_digest="790764642607",
    )  # fmt: skip
    assert config["retrieval"] == {
        "type": "dense", "embedding_model": "bge-m3", "embedding_digest": "790764642607", "k": 10,
    }  # fmt: skip


# 11. La liste `corpus` vient de l'inventaire, pas des questions
def test_inventory_ids_lists_every_text_even_without_questions(tmp_path):
    inventory = tmp_path / "inventaire.csv"
    inventory.write_text("id,titre\nLBC-01,a\nLBC-09,sans question\n", encoding="utf-8")
    assert inventory_ids(inventory) == ["LBC-01", "LBC-09"]


# 7. Exactement 100 caractères partagés : l'article est solidement trouvé, pas indulgent
def test_hit_with_exactly_threshold_chars_is_not_a_thin_hit():
    questions = [make_question("Q1", "LBC-01:2")]
    search = fake_search({"question Q1": {1: make_chunk("c", "LBC-01", [2], start=900, end=1100)}})
    spans = {("LBC-01", 2): (1000, 5000)}  # [900, 1100[ partage [1000, 1100[ = 100 caractères
    indulgences = evaluate(questions, search, article_spans=spans)["metrics"]["indulgences"]
    assert indulgences["thin_hits"] == 0
    assert indulgences["thin_hit_chars"] == 100


# 3. k vient de la configuration du run
def test_write_run_uses_k_from_config(tmp_path):
    questions = [make_question("Q1", "LBC-01:2")]
    search = fake_search({"question Q1": {7: make_chunk("c", "LBC-01", [2])}})  # rang 7
    run_dir = tmp_path / "run"
    config = {"run_id": "r", "retrieval": {"type": "fake", "k": 5}}
    write_run(run_dir, config, questions, search, SPANS)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["global"]["recall@10"] == 0.0  # avec k=10 il serait 1.0
    traces = (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(json.loads(traces[0])["chunks"]) == 5
    assert "k: 5" in (run_dir / "config.yaml").read_text(encoding="utf-8")


# 6 et 14. Couples écrits triés et normalisés, même trouvés ou attendus dans le désordre
def test_attendus_and_trouves_are_sorted_in_per_question_csv(tmp_path):
    # Six couples : sans tri, l'ordre d'un ensemble ne serait presque jamais l'ordre croissant.
    numbers = [5, 3, 6, 2, 4, 1]
    questions = [make_question("Q1", " ; ".join(f"LBC-01:{n}" for n in numbers))]
    placements = {i + 1: make_chunk(f"c{n}", "LBC-01", [n]) for i, n in enumerate(numbers)}
    search = fake_search({"question Q1": placements})
    spans = {("LBC-01", n): (0, 1000) for n in numbers}
    run_dir = tmp_path / "run"
    write_run(run_dir, {"run_id": "r"}, questions, search, spans)
    with open(run_dir / "per_question.csv", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    ordered = " ; ".join(f"LBC-01:{n}" for n in range(1, 7))
    assert row["trouves@10"] == ordered
    assert row["attendus"] == ordered


# 8. Un article de chunk qui n'est pas un entier est une erreur (bool refusé aussi)
@pytest.mark.parametrize("articles", [["2"], [True], [2.0]])
def test_chunk_pairs_rejects_non_integer_articles(articles):
    with pytest.raises(TypeError):
        chunk_pairs(make_chunk("c", "LBC-01", articles))


# 9. Deux articles de même numéro dans un texte : erreur, pas de choix silencieux
def test_duplicate_article_in_a_text_is_an_error(tmp_path):
    (tmp_path / "LBC-01").mkdir()
    pages = [{"texte_id": "LBC-01", "page": 1, "text": "Article 1\nun\nArticle 1\ndeux\n"}]
    (tmp_path / "LBC-01" / "pages.jsonl").write_text(
        "\n".join(json.dumps(p) for p in pages), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_article_spans(tmp_path, ["LBC-01"])


# 11. Test de fumée du point d'entrée, écrit sous tmp_path
def test_main_fake_writes_the_four_files(tmp_path, monkeypatch):
    corpus = Path(__file__).parent.parent / "corpus" / "processed"
    if not all((corpus / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)):
        pytest.skip("corpus/processed absent")
    monkeypatch.setattr(run, "git_state", lambda root: ("abc1234", False))
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")
    run.main(["--fake", "smoke", "--experiments-dir", str(tmp_path)])
    names = sorted(p.name for p in (tmp_path / "smoke").iterdir())
    assert names == ["config.yaml", "metrics.json", "per_question.csv", "traces.jsonl"]
    config_text = (tmp_path / "smoke" / "config.yaml").read_text(encoding="utf-8")
    assert "abc1234" in config_text
    config = yaml.safe_load(config_text)
    assert config["corpus"] == [f"LBC-0{i}" for i in range(1, 7)]  # les 6 textes de l'inventaire
    assert config["date"] and config["hypothesis"]


# 12. Les empreintes qui diffèrent entre deux configs sont listées
def fingerprints(**changes):
    config = {
        "questions_sha": "q1",
        "corpus_sha": {"LBC-01": "a", "LBC-02": "b"},
        "retrieval": {"embedding_digest": "d1", "k": 10},
        "date": "2026-11-07",
    }
    config.update(changes)
    return config


def test_diff_config_is_empty_for_identical_fingerprints():
    assert diff_config(fingerprints(), fingerprints(date="2026-12-01")) == []  # la date n'en est pas une


def test_diff_config_lists_each_changed_fingerprint():
    new = fingerprints(
        questions_sha="q2",
        corpus_sha={"LBC-01": "a", "LBC-02": "CHANGED"},
        retrieval={"embedding_digest": "d2", "k": 10},
    )
    assert diff_config(fingerprints(), new) == [
        "questions_sha", "corpus_sha.LBC-02", "retrieval.embedding_digest",
    ]  # fmt: skip


def test_diff_config_reports_a_changed_pipeline():
    old = fingerprints(pipeline={"retrievers": ["dense"], "fusion": "none", "reranker": "none"})
    new = fingerprints(pipeline={"retrievers": ["bm25"], "fusion": "none", "reranker": "none"})
    assert diff_config(old, new) == ["pipeline"]
    assert diff_config(old, old) == []


def test_diff_config_reports_the_bm25_run_against_a_run_without_bm25():
    # `nettoyage` : pipeline dense seul, pas de clé bm25 ; `hybride` : dense + bm25 + rrf.
    old = fingerprints(pipeline={"retrievers": ["dense"], "fusion": "none", "reranker": "none"})
    hybrid_pipeline = {
        "retrievers": ["dense", "bm25"], "fusion": "rrf", "rrf_k": 60, "depth": 50,
        "reranker": "none",
    }
    new = fingerprints(pipeline=hybrid_pipeline, bm25={"k1": 1.5, "b": 0.75, "tokenization": {}})
    assert diff_config(old, new) == ["pipeline", "bm25"]
    changed_b = fingerprints(pipeline=hybrid_pipeline, bm25={"k1": 1.5, "b": 0.5, "tokenization": {}})
    assert diff_config(new, changed_b) == ["bm25"]


def test_diff_config_reports_a_changed_reranker_section():
    section = {"model": "m", "revision": "r1", "device": "mps", "dtype": "float16"}
    old = fingerprints(reranker=section)
    assert diff_config(old, fingerprints(reranker=dict(section))) == []
    for change in ({"revision": "r2"}, {"device": "cpu"}, {"dtype": "float32"}):
        assert diff_config(old, fingerprints(reranker={**section, **change})) == ["reranker"]
    assert diff_config(fingerprints(reranker="none"), old) == ["reranker"]  # run sans reranker


def test_diff_config_reports_a_text_added_or_removed():
    new = fingerprints(corpus_sha={"LBC-01": "a", "LBC-03": "c"})
    assert diff_config(fingerprints(), new) == ["corpus_sha.LBC-02", "corpus_sha.LBC-03"]


# 13. Le lanceur accepte une recherche dense injectée ; il signale une empreinte qui a changé
def constant_embed(texts):
    return np.ones((len(texts), 4))


@pytest.fixture
def dense_env(tmp_path, monkeypatch):
    corpus = Path(__file__).parent.parent / "corpus" / "processed"
    if not all((corpus / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)):
        pytest.skip("corpus/processed absent")
    monkeypatch.setattr(run, "git_state", lambda root: ("abc1234", False))
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")

    def make_index(name, digest, embed=constant_embed):
        index = build_corpus_index(
            corpus, run.ROOT / "corpus" / "inventaire.csv", embed, "fake", digest
        )
        index.save(tmp_path / name)
        return tmp_path / name

    return tmp_path, make_index


def injected(digest):
    """Embed, lecteur de digest et déchargement injectés (aucun appel à Ollama)."""
    return {"embed": constant_embed, "digest": lambda model: digest, "unload": lambda model: None}


def dense_args(tmp_path, run_id, index_dir, *extra):
    return ["--dense", run_id, "--model", "fake", "--index-dir", str(index_dir),
            "--hypothesis", "h", "--experiments-dir", str(tmp_path / "exp"), *extra]  # fmt: skip


def test_main_dense_with_injected_embed_writes_the_four_files(dense_env):
    tmp_path, make_index = dense_env
    run.main(dense_args(tmp_path, "d1", make_index("idx", "dig1")), **injected("dig1"))
    names = sorted(p.name for p in (tmp_path / "exp" / "d1").iterdir())
    assert names == ["config.yaml", "metrics.json", "per_question.csv", "traces.jsonl"]
    config = yaml.safe_load((tmp_path / "exp" / "d1" / "config.yaml").read_text(encoding="utf-8"))
    assert config["retrieval"] == {
        "type": "dense", "embedding_model": "fake", "embedding_digest": "dig1", "k": 10,
    }  # fmt: skip
    assert config["hypothesis"] == "h"


# Ticket 02 (phase 2), points 2 et 7 : le run dense passe par le pipeline décrit en config
def test_main_dense_runs_the_configured_pipeline_and_records_fingerprints_in_the_trace(dense_env):
    tmp_path, make_index = dense_env
    index_dir = make_index("idx", "dig1")
    run.main(dense_args(tmp_path, "d1", index_dir), **injected("dig1"))
    run_dir = tmp_path / "exp" / "d1"
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["pipeline"] == {
        "retrievers": ["dense"], "fusion": "none", "reranker": "none",
    }  # fmt: skip  # un seul k : celui de retrieval
    trace = json.loads((run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    assert trace["schema_version"] == 2
    assert trace["versions"]["index_sha"] == meta["chunks_sha"]
    assert trace["versions"]["inventory_sha"] == sha256_file(run.ROOT / "corpus" / "inventaire.csv")
    assert trace["versions"]["embedding_digest"] == "dig1"
    assert [s["name"] for s in trace["stages"]] == ["dense"]
    assert trace["stages"][0]["duration_ms"] >= 0
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["by_stage"]["dense"] == metrics["global"]


# Ticket 07 (phase 2), points 9 et 10 : --hybrid construit BM25 en mémoire depuis l'index
def test_main_hybrid_writes_the_hybrid_pipeline_and_the_bm25_settings_in_config(dense_env):
    tmp_path, make_index = dense_env
    index_dir = make_index("idx", "dig1")
    run.main(dense_args(tmp_path, "h1", index_dir, "--hybrid"), **injected("dig1"))
    run_dir = tmp_path / "exp" / "h1"
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["pipeline"] == {
        "retrievers": ["dense", "bm25"], "fusion": "rrf", "rrf_k": 60, "depth": 50,
        "reranker": "none",
    }  # fmt: skip
    assert config["bm25"] == {"k1": 1.5, "b": 0.75, "tokenization": tokenization_config()}
    assert config["retrieval"]["k"] == 10
    trace = json.loads((run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert [s["name"] for s in trace["stages"]] == ["dense", "bm25", "fused"]
    assert len(trace["chunks"]) == 10  # la fusion garde 10 candidats
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["by_stage"]) == {"dense", "bm25", "fused"}
    assert metrics["by_stage"]["fused"] == metrics["global"]


def test_hybrid_without_dense_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["--fake", "x", "--hybrid", "--experiments-dir", str(tmp_path)])
    assert "--hybrid" in capsys.readouterr().err


# Ticket 08 (phase 2), points 8 et 11 : --rerank ajoute le reranker (injecté) au pipeline dense
class FakeReranker:
    """Reranker factice : score = longueur du texte ; 3 candidats « tronqués » à chaque appel."""

    name = "fake-reranker"
    truncated = 3

    def rerank(self, question, texts):
        return [float(len(text)) for text in texts]

    def describe(self):
        return {
            "model": "fake/reranker", "revision": "rev0", "max_length": 512, "truncation": True,
            "device": "cpu", "dtype": "float32", "batch_size": 16,
        }  # fmt: skip


def test_main_rerank_writes_pipeline_reranker_section_stage_trace_and_by_stage_metrics(dense_env):
    tmp_path, make_index = dense_env
    index_dir = make_index("idx", "dig1")
    run.main(
        dense_args(tmp_path, "r1", index_dir, "--rerank"), reranker=FakeReranker(), **injected("dig1")
    )
    run_dir = tmp_path / "exp" / "r1"
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["pipeline"] == {
        "retrievers": ["dense"], "fusion": "none", "reranker": "fake-reranker",
        "rerank_depth": 50,
    }  # fmt: skip
    assert config["reranker"] == FakeReranker().describe()
    assert config["retrieval"]["k"] == 10
    trace = json.loads((run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    dense, rerank = trace["stages"]
    assert (dense["name"], len(dense["candidates"])) == ("dense", 50)
    assert (rerank["name"], len(rerank["candidates"])) == ("rerank", 10)
    assert rerank["duration_ms"] >= 0 and rerank["truncated"] == 3
    assert "truncated" not in dense
    assert set(rerank["candidates"][0]["scores"]) == {"dense", "rerank"}
    assert len(trace["chunks"]) == 10  # le reranker rend k candidats
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["by_stage"]) == {"dense", "rerank"}
    assert metrics["by_stage"]["rerank"] == metrics["global"]
    for name in ("dense", "rerank"):
        assert {"recall@10", "mrr"} <= set(metrics["by_stage"][name])


def test_rerank_and_hybrid_together_are_refused(dense_env, capsys):
    tmp_path, make_index = dense_env
    args = dense_args(tmp_path, "x", make_index("idx", "dig1"), "--rerank", "--hybrid")
    with pytest.raises(SystemExit):
        run.main(args, reranker=FakeReranker(), **injected("dig1"))
    assert "--rerank" in capsys.readouterr().err


def test_rerank_without_dense_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["--fake", "x", "--rerank", "--experiments-dir", str(tmp_path)])
    assert "--rerank" in capsys.readouterr().err


# Ticket 02 (phase 2), point 9 : intégration, sautée sans Ollama, sans index ou sans corpus
@pytest.mark.ollama
def test_baseline_relaunched_with_the_new_contracts_gives_the_same_phase1_scores(
    tmp_path, monkeypatch
):
    baseline = run.ROOT / "experiments" / "baseline-naive"
    index_dir = run.ROOT / "indexes" / "bge-m3"
    corpus = run.ROOT / "corpus" / "processed"
    for needed in ("per_question.csv", "traces.jsonl"):  # non versionnés : produits par le run local
        if not (baseline / needed).exists():
            pytest.skip(f"experiments/baseline-naive/{needed} absent (non versionné)")
    if not (index_dir / "meta.json").exists():
        pytest.skip("indexes/bge-m3 absent")
    if not all((corpus / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)):
        pytest.skip("corpus/processed absent")
    try:
        import ollama

        ollama.list()
    except Exception:
        pytest.skip("Ollama ne tourne pas")
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")
    run.main(["--dense", "again", "--hypothesis", "h", "--experiments-dir", str(tmp_path)])
    new_dir = tmp_path / "again"
    old = json.loads((baseline / "metrics.json").read_text(encoding="utf-8"))
    new = json.loads((new_dir / "metrics.json").read_text(encoding="utf-8"))
    for key in ("n_questions", "n_scored", "global", "by_type", "by_difficulty", "indulgences"):
        assert new[key] == old[key]
    assert new["by_stage"]["dense"] == old["global"]
    with open(baseline / "per_question.csv", encoding="utf-8", newline="") as f:
        expected = list(csv.DictReader(f))
    with open(new_dir / "per_question.csv", encoding="utf-8", newline="") as f:
        actual = list(csv.DictReader(f))
    phase1 = list(expected[0].keys())
    assert [{c: r[c] for c in phase1} for r in actual] == expected
    # Les champs de la trace v1 (`id`, `chunks`) sont inchangés
    old_traces = [json.loads(x) for x in (baseline / "traces.jsonl").read_text("utf-8").splitlines()]
    new_traces = [json.loads(x) for x in (new_dir / "traces.jsonl").read_text("utf-8").splitlines()]
    assert [{"id": t["id"], "chunks": t["chunks"]} for t in new_traces] == [
        {"id": t["id"], "chunks": t["chunks"]} for t in old_traces
    ]


def test_rerun_warns_about_each_changed_fingerprint(dense_env):
    tmp_path, make_index = dense_env
    run.main(dense_args(tmp_path, "d1", make_index("idx1", "dig1")), **injected("dig1"))
    with pytest.warns(UserWarning, match="retrieval.embedding_digest"):
        run.main(
            dense_args(tmp_path, "d2", make_index("idx2", "dig2"), "--rerun-of", "d1"),
            **injected("dig2"),
        )


# Audit 1 : un index construit sur un autre corpus que l'actuel est refusé
def test_dense_run_refuses_an_index_built_on_another_corpus(dense_env):
    tmp_path, make_index = dense_env
    index_dir = make_index("idx", "dig1")
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    processed = run.ROOT / "corpus" / "processed"
    ids = inventory_ids(run.ROOT / "corpus" / "inventaire.csv")
    assert meta["corpus_sha"] == corpus_hashes(processed, ids)  # empreintes enregistrées au build
    meta["corpus_sha"]["LBC-03"] = "0" * 64  # comme si pages.jsonl de LBC-03 avait changé
    (index_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SystemExit, match="LBC-03"):
        run.main(dense_args(tmp_path, "d1", index_dir), **injected("dig1"))
    assert not (tmp_path / "exp" / "d1").exists()


# Audit 2 : le digest du modèle installé est relu au run et doit être celui de l'index
def test_dense_run_refuses_when_installed_model_digest_differs_from_index(dense_env):
    tmp_path, make_index = dense_env
    with pytest.raises(SystemExit, match="digest"):
        run.main(dense_args(tmp_path, "d1", make_index("idx", "dig1")), **injected("autre"))
    assert not (tmp_path / "exp" / "d1").exists()


# Audit 3 : un run dense exige une hypothèse (règle 8)
def test_dense_run_requires_a_hypothesis(dense_env, capsys):
    tmp_path, make_index = dense_env
    args = dense_args(tmp_path, "d1", make_index("idx", "dig1"))
    args = [a for a in args if a not in ("--hypothesis", "h")]
    with pytest.raises(SystemExit) as error:
        run.main(args, **injected("dig1"))
    assert error.value.code == 2  # erreur d'arguments argparse
    assert "--hypothesis" in capsys.readouterr().err


# Audit 4b : le corpus du config vient de l'inventaire, pas des questions
def test_fake_run_keeps_all_six_corpus_ids_when_questions_cover_one_text(tmp_path, monkeypatch):
    corpus = Path(__file__).parent.parent / "corpus" / "processed"
    if not all((corpus / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)):
        pytest.skip("corpus/processed absent")
    monkeypatch.setattr(run, "git_state", lambda root: ("abc1234", False))
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")
    only_lbc01 = [q for q in load_questions(QUESTIONS) if q["texte_id"] == "LBC-01"]
    monkeypatch.setattr(run, "load_questions", lambda path: only_lbc01)
    run.main(["--fake", "one", "--experiments-dir", str(tmp_path)])
    config = yaml.safe_load((tmp_path / "one" / "config.yaml").read_text(encoding="utf-8"))
    assert config["corpus"] == [f"LBC-0{i}" for i in range(1, 7)]


# Audit 4c : le chunking du config est celui de l'index, pas une constante
def test_dense_config_chunking_comes_from_the_index(dense_env):
    tmp_path, make_index = dense_env
    index_dir = make_index("idx", "dig1")
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    meta["chunking"] = {"strategy": "fixed", "size": 500, "overlap": 50}
    (index_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    run.main(dense_args(tmp_path, "d1", index_dir), **injected("dig1"))
    config = yaml.safe_load((tmp_path / "exp" / "d1" / "config.yaml").read_text(encoding="utf-8"))
    assert config["chunking"] == {"strategy": "fixed", "size": 500, "overlap": 50}


# Audit 5 : chunking, k et modèle d'embedding comptent aussi dans la comparaison
@pytest.mark.parametrize(
    "change, key",
    [
        ({"chunking": {"strategy": "fixed", "size": 500, "overlap": 50}}, "chunking"),
        ({"retrieval": {"embedding_digest": "d1", "k": 5, "embedding_model": "m1"}}, "retrieval.k"),
        ({"retrieval": {"embedding_digest": "d1", "k": 10, "embedding_model": "m2"}},
         "retrieval.embedding_model"),
    ],
)  # fmt: skip
def test_diff_config_also_compares_chunking_k_and_embedding_model(change, key):
    old = fingerprints(chunking=CHUNKING)
    old["retrieval"]["embedding_model"] = "m1"
    new = fingerprints(chunking=CHUNKING)
    new["retrieval"]["embedding_model"] = "m1"
    new.update(change)
    assert diff_config(old, new) == [key]


# Ticket 01 de la phase 2 (D-016) : un inventaire incohérent est refusé au démarrage
def test_run_refuses_an_incoherent_inventory_before_any_search(tmp_path):
    bad = tmp_path / "inventaire.csv"
    bad.write_text("id,statut,remplace_par\nT-1,abrogee,\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        run.main(["--fake", "x", "--experiments-dir", str(tmp_path / "exp")], inventory=bad)
    assert "ligne 2" in str(exit_info.value) and "statut" in str(exit_info.value)
    assert not (tmp_path / "exp").exists()


# Ticket 01 de la phase 2 (D-016) : l'empreinte de l'inventaire est dans config.yaml
def test_main_records_the_inventory_fingerprint_in_config_yaml(tmp_path, monkeypatch):
    corpus = Path(__file__).parent.parent / "corpus" / "processed"
    if not all((corpus / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)):
        pytest.skip("corpus/processed absent")
    monkeypatch.setattr(run, "git_state", lambda root: ("abc1234", False))
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")
    run.main(["--fake", "inv", "--experiments-dir", str(tmp_path)])
    config = yaml.safe_load((tmp_path / "inv" / "config.yaml").read_text(encoding="utf-8"))
    assert config["inventory_sha"] == sha256_file(run.ROOT / "corpus" / "inventaire.csv")


def test_diff_config_reports_a_changed_inventory_fingerprint():
    assert diff_config(fingerprints(inventory_sha="i1"), fingerprints(inventory_sha="i2")) == [
        "inventory_sha"
    ]
    assert diff_config(fingerprints(inventory_sha="i1"), fingerprints(inventory_sha="i1")) == []


def test_config_sha_changes_with_the_inventory_fingerprint(tmp_path):
    _, first = pipeline_run(tmp_path, "r1", inventory_sha="a" * 64)
    _, other = pipeline_run(tmp_path, "r2", inventory_sha="b" * 64)
    assert other["versions"]["config_sha"] != first["versions"]["config_sha"]


# Ticket 06 (phase 2), point 6 : intervalles d'articles calculés sur les pages nettoyées
def test_article_spans_are_computed_on_the_cleaned_pages_when_cleaning_is_given(tmp_path):
    (tmp_path / "LBC-01").mkdir()
    page = {"texte_id": "LBC-01", "page": 2, "text": "Article 1\nabc\n12\nArticle 2\ny\n"}
    (tmp_path / "LBC-01" / "pages.jsonl").write_text(json.dumps(page), encoding="utf-8")
    raw = load_article_spans(tmp_path, ["LBC-01"])
    cleaned = load_article_spans(tmp_path, ["LBC-01"], cleaning=["page_numbers"])
    assert raw[("LBC-01", 2)][0] == len("Article 1\nabc\n12\n")
    assert cleaned[("LBC-01", 2)][0] == len("Article 1\nabc\n")  # la ligne « 12 » n'y est plus


def test_dense_run_on_a_cleaned_index_records_it_and_computes_spans_with_the_same_cleaning(
    dense_env, monkeypatch
):
    tmp_path, make_index = dense_env
    corpus = run.ROOT / "corpus" / "processed"
    plain = make_index("plain", "dig1")
    cleaned = build_corpus_index(
        corpus, run.ROOT / "corpus" / "inventaire.csv", constant_embed, "fake", "dig1",
        chunking="dispositions", cleaning=["page_numbers"], log=lambda m: None,
    )  # fmt: skip
    cleaned.save(tmp_path / "cleaned")
    seen = []
    real = run.load_article_spans
    monkeypatch.setattr(
        run, "load_article_spans",
        lambda corpus_dir, ids, cleaning=(): seen.append(list(cleaning)) or real(corpus_dir, ids, cleaning),
    )  # fmt: skip
    run.main(dense_args(tmp_path, "d1", plain), **injected("dig1"))
    with pytest.warns(UserWarning, match="chunking"):
        run.main(dense_args(tmp_path, "d2", tmp_path / "cleaned", "--rerun-of", "d1"),
                 **injected("dig1"))  # fmt: skip
    config = yaml.safe_load((tmp_path / "exp" / "d2" / "config.yaml").read_text(encoding="utf-8"))
    assert config["chunking"] == {
        "strategy": "dispositions", "cleaning": ["page_numbers"], "cleaning_sha": rules_sha(),
    }  # fmt: skip
    assert seen[-1] == ["page_numbers"]


def test_dense_run_refuses_an_index_cleaned_with_other_rules(dense_env):
    """Règles modifiées après le build : les intervalles du score ne s'aligneraient plus."""
    tmp_path, _ = dense_env
    cleaned = build_corpus_index(
        run.ROOT / "corpus" / "processed", run.ROOT / "corpus" / "inventaire.csv",
        constant_embed, "fake", "dig1", chunking="dispositions", cleaning=["page_numbers"],
        log=lambda m: None,
    )  # fmt: skip
    cleaned.chunking["cleaning_sha"] = "0" * 64  # index construit avec une autre version
    cleaned.save(tmp_path / "stale")
    with pytest.raises(SystemExit, match="nettoyage"):
        run.main(dense_args(tmp_path, "d3", tmp_path / "stale"), **injected("dig1"))


# Ticket 08b, points 9 et 10 : trace de l'embedding de phase 1 et durée de la question
def test_embedding_info_goes_into_the_dense_stage_trace_and_adds_to_search_ms():
    questions = [make_question("Q1", "LBC-01:2"), make_question("Q2", "LBC-01:2")]
    info = {
        "question Q1": {"source": "ollama", "duration_ms": 300.0},
        "question Q2": {"source": "cache", "duration_ms": 1.0},
    }
    clock = iter([0.0, 0.010, 1.0, 1.020]).__next__  # le pipeline dure 10 ms puis 20 ms
    result = evaluate(questions, fake_search({}), SPANS, clock=clock, embedding_info=info)
    stages = [t["stages"][0] for t in result["traces"]]
    assert [s["embedding"] for s in stages] == [info["question Q1"], info["question Q2"]]
    assert result["metrics"]["search_ms"]["median"] == pytest.approx((310 + 21) / 2)


def test_without_embedding_info_the_trace_and_the_duration_are_unchanged():
    questions = [make_question("Q1", "LBC-01:2")]
    clock = iter([0.0, 0.010]).__next__
    result = evaluate(questions, fake_search({}), SPANS, clock=clock)
    assert "embedding" not in result["traces"][0]["stages"][0]
    assert result["metrics"]["search_ms"]["median"] == pytest.approx(10)


def test_the_rerank_source_reaches_the_trace_only_when_the_stage_has_one():
    class WithSource(RerankSearch):
        def run(self, question, k):
            result = super().run(question, k)
            result["stages"][1]["source"] = "cache"
            return result

    questions = [make_question("Q1", "LBC-01:2")]
    plain = evaluate(questions, RerankSearch([2], [2]), SPANS)["traces"][0]["stages"]
    cached = evaluate(questions, WithSource([2], [2]), SPANS)["traces"][0]["stages"]
    assert "source" not in plain[1]
    assert cached[1]["source"] == "cache"


# Ticket 08b : run en deux phases (--rerank), caches (--cache), bloc `execution`
def hash_embed(texts):
    """Embed factice déterministe : le vecteur dépend du texte (sha256 -> 4 flottants, norme 1).

    Contrairement à `constant_embed`, deux textes différents n'ont pas le même vecteur : un
    mélange de questions change donc le classement dense.
    """
    vectors = []
    for text in texts:
        raw = np.frombuffer(hashlib.sha256(text.encode("utf-8")).digest()[:16], dtype=np.uint32)
        vector = raw.astype(float) / 2**32 - 0.5
        vectors.append(vector / np.linalg.norm(vector))
    return np.array(vectors)


def bucket_embed(texts):
    """Embed factice des questions : 3 vecteurs possibles (selon la longueur du texte modulo 3).

    Des questions du même groupe ont les mêmes candidats, dans le même ordre : seule la
    question distingue alors leurs scores de reranker (une clé de cache sans la question les
    confondrait).
    """
    return hash_embed([f"groupe {len(text) % 3}" for text in texts])


class QuestionAwareReranker(FakeReranker):
    """Faux reranker dont le score dépend de la question ET du texte (sha256 du couple)."""

    def rerank(self, question, texts):
        return [
            int(hashlib.sha256(f"{question}\x00{text}".encode()).hexdigest()[:8], 16) / 2**32
            for text in texts
        ]


class JournalReranker(FakeReranker):
    """Faux reranker qui inscrit chaque appel dans un journal commun."""

    def __init__(self, journal):
        self.journal = journal

    def rerank(self, question, texts):
        self.journal.append(("rerank", question))
        return super().rerank(question, texts)


def journal_embed(journal, base=constant_embed):
    def embed(texts):
        journal.append(("embed", list(texts)))
        return base(texts)

    return embed


def run_two_phase(
    dense_env, run_id, *extra, journal=None, reranker=None, index_name="idx", embed=constant_embed,
    index_embed=None,
):
    """Lance `main --rerank` avec embed, déchargement et reranker factices journalisés."""
    tmp_path, make_index = dense_env
    journal = [] if journal is None else journal
    index_dir = tmp_path / index_name
    if not index_dir.exists():
        make_index(index_name, "dig1", index_embed or embed)
    run.main(
        dense_args(tmp_path, run_id, index_dir, "--rerank", *extra),
        embed=journal_embed(journal, embed), digest=lambda model: "dig1",
        reranker=reranker or JournalReranker(journal),
        unload=lambda model: journal.append(("unload", model)),
    )
    return journal


# Points 2 et 3 : une question par appel, tous les embeddings, puis le déchargement, puis le reclassement
def test_two_phase_run_embeds_every_question_then_unloads_then_reranks(dense_env):
    journal = run_two_phase(dense_env, "p1")
    kinds = [entry[0] for entry in journal]
    n_questions = len(load_questions(QUESTIONS))
    assert kinds == ["embed"] * n_questions + ["unload"] + ["rerank"] * n_questions
    assert all(len(entry[1]) == 1 for entry in journal if entry[0] == "embed")  # une par appel
    assert ("unload", "fake") in journal


# Point 5 (« sans --rerank ni --cache », cf. ticket 08b) : rien ne change ; point 11 : pas de bloc `execution`
def test_run_without_rerank_or_cache_does_not_unload_and_writes_no_execution_block(dense_env):
    tmp_path, make_index = dense_env
    unloaded = []
    run.main(
        dense_args(tmp_path, "d1", make_index("idx", "dig1")),
        **{**injected("dig1"), "unload": unloaded.append},
    )
    config = yaml.safe_load((tmp_path / "exp" / "d1" / "config.yaml").read_text(encoding="utf-8"))
    assert unloaded == [] and "execution" not in config


# Constat d'audit 3 : --cache sans --rerank (aussi avec --hybrid) ; le point 5 vise « sans
# --rerank ni --cache ». Aucun déchargement, mêmes scores que le run sans levier.
@pytest.mark.parametrize("flags", [[], ["--hybrid"]], ids=["dense", "hybrid"])
def test_cache_without_rerank_never_unloads_and_gives_the_scores_of_the_run_without_lever(
    dense_env, flags
):
    tmp_path, make_index = dense_env
    index_dir = make_index("idx", "dig1")
    unloaded = []
    env = {**injected("dig1"), "unload": unloaded.append}
    run.main(dense_args(tmp_path, "plain", index_dir, *flags), **env)
    cache = ["--cache", "--cache-dir", str(tmp_path / "cache")]
    for name in ("cold", "warm"):
        run.main(dense_args(tmp_path, name, index_dir, *flags, *cache), **env)
    exp = tmp_path / "exp"
    assert unloaded == []
    config = yaml.safe_load((exp / "warm" / "config.yaml").read_text(encoding="utf-8"))
    assert config["execution"] == {"two_phase": False, "cache": True}
    for name in ("cold", "warm"):
        assert (exp / name / "per_question.csv").read_text("utf-8") == (
            exp / "plain" / "per_question.csv"
        ).read_text("utf-8")


def test_cache_without_dense_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["--fake", "x", "--cache", "--experiments-dir", str(tmp_path)])
    assert "--cache" in capsys.readouterr().err


# Point 11 : bloc `execution` dans config.yaml, hors config_sha et diff_config
def test_execution_block_records_the_two_levers_but_changes_neither_config_sha_nor_diff(dense_env):
    run_two_phase(dense_env, "e1", "--cache", "--cache-dir", str(dense_env[0] / "cache"))
    tmp_path = dense_env[0]
    config = yaml.safe_load((tmp_path / "exp" / "e1" / "config.yaml").read_text(encoding="utf-8"))
    assert config["execution"] == {"two_phase": True, "cache": True}
    without = {k: v for k, v in config.items() if k != "execution"}
    assert run.config_sha(config) == run.config_sha(without)
    assert diff_config(without, config) == []


# Points 6 et 9 : cache chaud -> aucun embed, aucun déchargement, sources « cache » dans la trace
def test_warm_cache_run_calls_neither_embed_nor_unload_nor_the_model_and_says_so_in_the_trace(
    dense_env,
):
    tmp_path = dense_env[0]
    cache = ["--cache", "--cache-dir", str(tmp_path / "cache")]
    run_two_phase(dense_env, "cold", *cache)
    journal = run_two_phase(dense_env, "warm", *cache)
    assert journal == []
    cold, warm = (
        json.loads((tmp_path / "exp" / name / "traces.jsonl").read_text("utf-8").splitlines()[0])
        for name in ("cold", "warm")
    )
    assert cold["stages"][0]["embedding"]["source"] == "ollama"
    assert warm["stages"][0]["embedding"]["source"] == "cache"
    assert (cold["stages"][1]["source"], warm["stages"][1]["source"]) == ("model", "cache")
    assert warm["stages"][0]["embedding"]["duration_ms"] >= 0


# Point 1 : acceptation. Sans levier, deux phases à froid, deux phases à chaud : mêmes résultats
def test_runs_with_two_phases_and_cache_cold_then_warm_equal_the_run_without_any_lever(dense_env):
    tmp_path, make_index = dense_env
    index_dir = make_index("idx", "dig1", hash_embed)
    # Référence : le pipeline sans aucun levier (embed direct, un seul reranker non enveloppé).
    index = run.load_index(index_dir, bucket_embed, "fake")
    pipeline = run.Pipeline.from_config(
        {"retrievers": ["dense"], "fusion": "none", "reranker": "fake-reranker"},
        {"dense": index.search, "fake-reranker": QuestionAwareReranker()}, k=run.K,
    )
    corpus = run.ROOT / "corpus" / "processed"
    ids = sorted(run.load_registry_or_exit(run.ROOT / "corpus" / "inventaire.csv").ids())
    run.write_run(
        tmp_path / "exp" / "plain", {"retrieval": {"k": run.K}}, load_questions(QUESTIONS),
        pipeline, load_article_spans(corpus, ids, index.chunking.get("cleaning", [])),
    )
    cache = ["--cache", "--cache-dir", str(tmp_path / "cache")]
    for name in ("cold", "warm"):
        run_two_phase(
            dense_env, name, *cache, embed=bucket_embed, index_embed=hash_embed, reranker=QuestionAwareReranker()
        )
    exp = tmp_path / "exp"

    def metrics_without_search_ms(name):
        metrics = json.loads((exp / name / "metrics.json").read_text(encoding="utf-8"))
        for key in ("search_ms", "latency_ms", "machine"):  # durées et machine, pas des scores
            metrics.pop(key, None)
        return metrics

    for name in ("cold", "warm"):
        assert (exp / name / "per_question.csv").read_text("utf-8") == (
            exp / "plain" / "per_question.csv"
        ).read_text("utf-8")
        assert metrics_without_search_ms(name) == metrics_without_search_ms("plain")


# Ticket 01, point 4 : un run refuse un jeu invalide ; --jeu limite le run à un jeu
def _real_corpus_or_skip():
    corpus = Path(__file__).parent.parent / "corpus" / "processed"
    if not all((corpus / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)):
        pytest.skip("corpus/processed absent")


def test_run_on_an_invalid_question_set_stops_and_lists_the_problems(tmp_path, monkeypatch):
    _real_corpus_or_skip()
    rows = load_questions(QUESTIONS)[:2]
    rows[1] = {**rows[1], "type_question": "inconnu"}
    monkeypatch.setattr(run, "load_questions", lambda path: rows)
    with pytest.raises(SystemExit) as stopped:
        run.main(["--fake", "bad", "--experiments-dir", str(tmp_path)])
    message = str(stopped.value)
    assert rows[1]["id"] in message
    assert "type_question" in message
    assert not (tmp_path / "bad").exists()  # aucun score ne sort d'un jeu invalide


def test_run_with_jeu_option_keeps_only_the_questions_of_that_set(tmp_path, monkeypatch):
    _real_corpus_or_skip()
    monkeypatch.setattr(run, "git_state", lambda root: ("abc1234", False))
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")
    first, second = load_questions(QUESTIONS)[:2]
    monkeypatch.setattr(run, "load_questions", lambda path: [first, {**second, "jeu": "test"}])
    run.main(["--fake", "only", "--jeu", "reglage", "--experiments-dir", str(tmp_path)])
    with open(tmp_path / "only" / "per_question.csv", encoding="utf-8", newline="") as f:
        ids = [row["id"] for row in csv.DictReader(f)]
    assert ids == [first["id"]]


def test_run_shows_the_gap_to_the_d033_distribution_when_the_set_has_test_questions(
    tmp_path, monkeypatch, capsys
):
    _real_corpus_or_skip()
    monkeypatch.setattr(run, "git_state", lambda root: ("abc1234", False))
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")
    first, second = load_questions(QUESTIONS)[:2]  # Q001 et Q002 : deux `simple`
    monkeypatch.setattr(run, "load_questions", lambda path: [first, {**second, "jeu": "test"}])
    run.main(["--fake", "gap", "--experiments-dir", str(tmp_path)])
    assert "simple : 1 sur 8 (écart -7)" in capsys.readouterr().out


def test_run_shows_no_gap_when_the_set_has_no_test_question(tmp_path, monkeypatch, capsys):
    _real_corpus_or_skip()
    monkeypatch.setattr(run, "git_state", lambda root: ("abc1234", False))
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")
    run.main(["--fake", "nogap", "--experiments-dir", str(tmp_path)])
    assert "écart" not in capsys.readouterr().out


# Audit 1 : le jeu choisi par --jeu est consigné dans la config, l'empreinte et le diff
def _run_fake_config(tmp_path, monkeypatch, run_id, *extra):
    monkeypatch.setattr(run, "git_state", lambda root: ("abc1234", False))
    monkeypatch.setattr(run, "tesseract_version", lambda: "tesseract 0.0.0")
    first, second = load_questions(QUESTIONS)[:2]
    monkeypatch.setattr(run, "load_questions", lambda path: [first, {**second, "jeu": "test"}])
    run.main(["--fake", run_id, *extra, "--experiments-dir", str(tmp_path)])
    return yaml.safe_load((tmp_path / run_id / "config.yaml").read_text(encoding="utf-8"))


def test_jeu_option_changes_config_sha_and_diff_config_for_the_same_questions_file(
    tmp_path, monkeypatch
):
    _real_corpus_or_skip()
    on_reglage = _run_fake_config(tmp_path, monkeypatch, "j1", "--jeu", "reglage")
    on_test = _run_fake_config(tmp_path, monkeypatch, "j2", "--jeu", "test")
    assert on_reglage["jeu"] == "reglage"
    assert config_sha(on_reglage) != config_sha(on_test)
    assert "jeu" in diff_config(on_reglage, on_test)


def test_run_without_jeu_option_keeps_the_config_and_fingerprint_unchanged(tmp_path, monkeypatch):
    _real_corpus_or_skip()
    config = _run_fake_config(tmp_path, monkeypatch, "j0")
    assert "jeu" not in config  # les runs sans option gardent leur config et leur empreinte


# Audit 5 : un jeu vide après le filtre --jeu arrête le run avec un message clair
def test_run_with_a_jeu_that_has_no_question_stops_with_a_clear_message(tmp_path, monkeypatch):
    _real_corpus_or_skip()
    monkeypatch.setattr(run, "load_questions", lambda path: load_questions(QUESTIONS)[:2])
    with pytest.raises(SystemExit) as stopped:
        run.main(["--fake", "vide", "--jeu", "test", "--experiments-dir", str(tmp_path)])
    assert "aucune question dans le jeu 'test'" in str(stopped.value)
    assert not (tmp_path / "vide").exists()


# Audit 8 : les attendus sont recontrôlés sur les articles du texte nettoyé (ceux du score)
def test_run_stops_when_an_expected_article_is_missing_from_the_cleaned_text(tmp_path, monkeypatch):
    _real_corpus_or_skip()
    first = load_questions(QUESTIONS)[0]  # attendus : LBC-02:6
    monkeypatch.setattr(run, "load_questions", lambda path: [first])
    real_spans = run.load_article_spans
    calls = []

    def spans_without_the_article_once_cleaned(corpus_dir, text_ids, cleaning=()):
        calls.append(cleaning)
        spans = real_spans(corpus_dir, text_ids, cleaning)
        if len(calls) > 1:  # second appel : texte nettoyé
            spans.pop(("LBC-02", 6))
        return spans

    monkeypatch.setattr(run, "load_article_spans", spans_without_the_article_once_cleaned)
    with pytest.raises(SystemExit) as stopped:
        run.main(["--fake", "nettoye", "--experiments-dir", str(tmp_path)])
    assert first["id"] in str(stopped.value)
    assert "attendus" in str(stopped.value)
    assert not (tmp_path / "nettoye").exists()


# Ticket 05 (phase 3), point 1 : métriques par type, niveau et origine sur un run factice
def classed_questions():
    """Six questions : 2 types, 2 niveaux, 2 origines (la 6e n'a ni niveau ni origine)."""
    def q(qid, attendus, type_question, niveau, origine):
        return {**make_question(qid, attendus, type_question), "niveau": niveau, "origine": origine}

    return [
        q("Q1", "LBC-01:2", "simple", "N1", "main"),
        q("Q2", "LBC-01:2", "simple", "N1", "main"),
        q("Q3", "LBC-01:2", "synonyme", "N2", "modele"),
        q("Q4", "LBC-01:2", "synonyme", "N2", "modele"),
        q("Q5", "LBC-01:2", "simple", "N1", "modele"),
        q("Q6", "LBC-01:2", "synonyme", "", ""),
    ]


def classed_search():
    """Rang du premier bon chunk : Q1 1, Q2 6, Q3 2, Q4 jamais, Q5 1, Q6 3."""
    hit = make_chunk("a", "LBC-01", [2])
    return fake_search({
        "question Q1": {1: hit}, "question Q2": {6: hit}, "question Q3": {2: hit},
        "question Q5": {1: hit}, "question Q6": {3: hit},
    })  # fmt: skip


def test_metrics_are_given_by_niveau_and_by_origine_as_by_hand():
    metrics = evaluate(classed_questions(), classed_search(), SPANS)["metrics"]
    # N1 = Q1, Q2, Q5 : recall@5 = (1 + 0 + 1) / 3, recall@10 = 1, mrr = (1 + 1/6 + 1) / 3
    n1 = metrics["by_niveau"]["N1"]
    assert n1["n"] == 3
    assert n1["recall@5"] == pytest.approx(2 / 3)
    assert n1["recall@10"] == pytest.approx(1.0)
    assert n1["mrr"] == pytest.approx((2 + 1 / 6) / 3)
    # origine « modele » = Q3, Q4, Q5 : recall@5 = 2/3, recall@10 = 2/3, mrr = (1/2 + 0 + 1) / 3
    modele = metrics["by_origine"]["modele"]
    assert modele["n"] == 3
    assert modele["recall@5"] == pytest.approx(2 / 3)
    assert modele["recall@10"] == pytest.approx(2 / 3)
    assert modele["mrr"] == pytest.approx(0.5)
    assert metrics["by_type"]["simple"]["n"] == 3


# Point 2 : une question sans niveau ou sans origine va dans « (vide) », elle n'est pas perdue
def test_a_question_without_niveau_or_origine_is_kept_in_the_empty_class():
    questions = classed_questions() + [make_question("Q7", "LBC-01:2")]  # sans les clés
    metrics = evaluate(questions, classed_search(), SPANS)["metrics"]
    for key in ("by_niveau", "by_origine"):
        assert metrics[key]["(vide)"]["n"] == 2  # Q6 (vide) et Q7 (clé absente)
        assert sum(c["n"] for c in metrics[key].values()) == metrics["n_scored"] == 7


# Point 3 : p50 et p95 par étape du pipeline, à partir des durées de chaque étape
class TimedStages:
    """Pipeline factice : la question n° i (1 à 20) a une étape dense de i ms et fusion de 2 i ms."""

    def __init__(self, names=("dense", "fused")):
        self.names = names

    def run(self, question, k):
        i = int(question.split("Q")[1])
        stages = [
            {"name": name, "candidates": [], "duration_ms": float(i * (1 + n))}
            for n, name in enumerate(self.names)
        ]
        return {"candidates": [make_chunk("x", "LBC-06", [99])], "stages": stages}


def test_latency_ms_gives_p50_and_p95_for_each_stage_present_and_only_those():
    questions = [make_question(f"Q{i}", "LBC-01:2") for i in range(1, 21)]
    metrics = evaluate(questions, TimedStages(), SPANS)["metrics"]
    assert set(metrics["latency_ms"]) == {"dense", "fused"}  # ni bm25 ni rerank
    # dense : 1 à 20 ms, médiane 10,5, rang ⌈0,95 × 20⌉ = 19 ; fused : le double
    assert metrics["latency_ms"]["dense"] == {"p50": 10.5, "p95": 19.0, "n": 20}
    assert metrics["latency_ms"]["fused"] == {"p50": 21.0, "p95": 38.0, "n": 20}


# Point 4 : empreinte de la machine, sans appel système réel
def test_machine_fingerprint_gathers_chip_memory_os_ollama_and_python_from_injected_probes():
    from src.trace import machine_fingerprint

    probes = {
        "cpu_model": lambda: "Puce factice M0",
        "memory_gb": lambda: 8.0,
        "os": lambda: "SystemeFactice-1.0",
        "ollama_version": lambda: "0.99.0",
        "python_version": lambda: "3.99.1",
    }
    assert machine_fingerprint(probes) == {
        "cpu_model": "Puce factice M0", "memory_gb": 8.0, "os": "SystemeFactice-1.0",
        "ollama_version": "0.99.0", "python_version": "3.99.1",
    }


def test_ollama_version_is_none_when_ollama_is_missing_or_fails():
    from src.trace import read_ollama_version

    def missing(*args, **kwargs):
        raise FileNotFoundError("ollama")

    assert read_ollama_version(runner=missing) is None


def test_ollama_version_is_read_from_the_version_line_even_after_a_warning_line():
    from src.trace import read_ollama_version

    class Done:
        stdout = "Warning: could not connect to a running Ollama instance\nollama version is 0.12.3\n"
        stderr = ""

    assert read_ollama_version(runner=lambda *a, **k: Done()) == "0.12.3"


def test_write_run_records_the_machine_in_metrics_json(tmp_path):
    machine = {"cpu_model": "Puce factice", "memory_gb": 8.0, "os": "X", "ollama_version": None,
               "python_version": "3.99"}  # fmt: skip
    write_run(tmp_path / "r", {"run_id": "r"}, [make_question("Q1", "LBC-01:2")], fake_search({}),
              SPANS, machine=machine)  # fmt: skip
    metrics = json.loads((tmp_path / "r" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["machine"] == machine


def test_a_plain_search_function_has_its_stage_latency_read_on_the_injected_clock(tmp_path):
    run_dir = small_run(tmp_path)  # horloge factice : chaque recherche dure 0,5 s
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["latency_ms"] == {"dense": {"p50": 500.0, "p95": 500.0, "n": 3}}


# Point 5 : les métriques existantes ne bougent pas (valeurs figées à la main sur small_run)
def test_existing_metrics_keep_their_keys_and_values_on_the_small_run(tmp_path):
    metrics = json.loads((small_run(tmp_path).joinpath("metrics.json")).read_text(encoding="utf-8"))
    # QA : trouvée au rang 2 (1 article sur 2) ; QC : jamais trouvée ; QR : refus, hors moyennes
    expected_global = {"n": 2, "recall@5": 0.25, "recall@10": 0.25, "mrr": 0.25}
    assert metrics["n_questions"] == 3 and metrics["n_scored"] == 2
    assert metrics["global"] == expected_global
    assert metrics["by_type"] == {
        "simple": {"n": 1, "recall@5": 0.5, "recall@10": 0.5, "mrr": 0.5},
        "synonyme": {"n": 1, "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0},
    }
    assert set(metrics["by_difficulty"]) == {"facile", "moyenne"}
    assert metrics["by_stage"] == {"dense": expected_global}
    assert metrics["search_ms"] == {"median": 500.0, "p95": 500.0}
    assert set(metrics["indulgences"]) == {"thin_hits", "thin_hit_chars", "non_dispositif_slots"}


def test_a_previous_run_folder_does_not_make_the_code_dirty(tmp_path):
    # Deux runs dans un même job : les résultats du premier ne sont pas du code modifié.
    def git(*args):
        subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.org", *args],
                       cwd=tmp_path, check=True, capture_output=True)  # fmt: skip

    git("init")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-m", "init")
    (tmp_path / "experiments" / "r1").mkdir(parents=True)
    (tmp_path / "experiments" / "r1" / "metrics.json").write_text("{}")
    assert git_state(tmp_path)[1] is False
    (tmp_path / "nouveau.py").write_text("y = 2\n")
    assert git_state(tmp_path)[1] is True


# Ticket 23, C : --citable-only retire les dispositions non citables avant la coupe au top k
def test_citable_only_filters_before_the_cut():
    def search(question, k):
        chunks = [make_chunk(f"c{i}", "LBC-01", [i]) for i in range(1, 7)]
        for i, chunk in enumerate(chunks):
            chunk["citable"] = i % 2 == 1  # le meilleur n'est pas citable
        return chunks[:k]

    assert [c["chunk_id"] for c in run.citable_only(search, 6)("q", 2)] == ["c2", "c4"]


def dispositions_index(tmp_path, digest="dig1"):
    corpus = Path(__file__).parent.parent / "corpus" / "processed"
    index = build_corpus_index(
        corpus, run.ROOT / "corpus" / "inventaire.csv", constant_embed, "fake", digest,
        chunking="dispositions", log=lambda message: None,
    )
    index.save(tmp_path / "disp")
    return tmp_path / "disp"


@pytest.mark.parametrize("extra", [(), ("--hybrid",), ("--rerank",)])
def test_main_citable_only_is_recorded_and_no_uncitable_chunk_reaches_any_stage(dense_env, extra):
    tmp_path, _ = dense_env
    index_dir = dispositions_index(tmp_path)
    reranker = FakeReranker() if extra == ("--rerank",) else None
    args = dense_args(tmp_path, "c1", index_dir, "--citable-only", *extra)
    run.main(args, reranker=reranker, **injected("dig1"))
    run_dir = tmp_path / "exp" / "c1"
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["citable_only"] is True
    for line in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines():
        for stage in json.loads(line)["stages"]:
            assert not [c for c in stage["candidates"] if c["unit_id"].endswith(":preambule")]
    assert config_sha(config) != config_sha({k: v for k, v in config.items() if k != "citable_only"})


def test_main_without_citable_only_keeps_the_config_and_the_preambles(dense_env):
    tmp_path, _ = dense_env
    index_dir = dispositions_index(tmp_path)
    run.main(dense_args(tmp_path, "d1", index_dir), **injected("dig1"))
    run_dir = tmp_path / "exp" / "d1"
    assert "citable_only" not in (run_dir / "config.yaml").read_text(encoding="utf-8")
    assert ":preambule" in (run_dir / "traces.jsonl").read_text(encoding="utf-8")


def test_config_sha_without_citable_only_is_unchanged():
    config = {"questions_sha": "q", "retrieval": {"k": 10}, "pipeline": {"retrievers": ["dense"]}}
    # Empreinte calculée avant l'ajout de l'option.
    assert config_sha(config) == "750eb9bd1ee256504cb08e82105e39fc0bd6d7c2cb70b01f5a355fd9f0b637f6"
    assert diff_config(config, {**config, "citable_only": True}) == ["citable_only"]


def test_citable_only_without_dense_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run.main(["--fake", "x", "--citable-only", "--experiments-dir", str(tmp_path)])
    assert "--citable-only" in capsys.readouterr().err


# Vocabulaire : la recherche reçoit la question complétée, la configuration le dit
def test_main_vocabulary_expands_the_embedded_question_and_is_recorded(dense_env):
    tmp_path, make_index = dense_env
    index_dir = make_index("idx", "dig1")
    asked = []

    def spy(texts):
        asked.extend(texts)
        return constant_embed(texts)

    run.main(dense_args(tmp_path, "v1", index_dir, "--vocabulary"), **{**injected("dig1"), "embed": spy})
    run_dir = tmp_path / "exp" / "v1"
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert set(config["vocabulary"]) == {"sha", "entries"}
    assert [t for t in asked if t.endswith("(Entreprises et Professions Non Financières Désignées)")]
    traces = (run_dir / "traces.jsonl").read_text(encoding="utf-8")
    assert "Entreprises et Professions" not in traces  # la question tracée reste celle de l'utilisateur
    assert diff_config({}, {"vocabulary": config["vocabulary"]}) == ["vocabulary"]
    assert config_sha(config) != config_sha({k: v for k, v in config.items() if k != "vocabulary"})


@pytest.mark.parametrize("extra", ["--hybrid", "--rerank", "--cache"])
def test_vocabulary_is_refused_with_another_variant(tmp_path, capsys, extra):
    with pytest.raises(SystemExit):
        run.main(dense_args(tmp_path, "x", tmp_path, "--vocabulary", extra))
    assert "--vocabulary" in capsys.readouterr().err
