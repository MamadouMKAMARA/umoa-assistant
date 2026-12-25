"""Intégration du ticket 01 de la phase 2 : l'index reconstruit sans statut redonne les scores.

Sautée si Ollama (bge-m3), `corpus/processed/` ou `experiments/baseline-naive/` sont absents.
"""
import json
from pathlib import Path

import pytest

from src.eval import run
from src.retrieval.index import build_corpus_index, embedding_digest, ollama_embed

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus" / "processed"
BASELINE = ROOT / "experiments" / "baseline-naive" / "metrics.json"


def ollama_has_bge_m3() -> bool:
    try:
        import ollama

        return any(m.model in {"bge-m3", "bge-m3:latest"} for m in ollama.list().models)
    except Exception:
        return False


@pytest.mark.ollama
@pytest.mark.skipif(not ollama_has_bge_m3(), reason="Ollama ou bge-m3 absent")
@pytest.mark.skipif(
    not all((CORPUS / f"LBC-0{i}" / "pages.jsonl").exists() for i in range(1, 7)),
    reason="corpus/processed absent",
)
@pytest.mark.skipif(not BASELINE.exists(), reason="experiments/baseline-naive absent")
def test_rebuilt_index_without_status_reproduces_the_baseline_scores(tmp_path):
    index = build_corpus_index(
        CORPUS, ROOT / "corpus" / "inventaire.csv", ollama_embed("bge-m3"), "bge-m3",
        embedding_digest("bge-m3"),
    )  # fmt: skip
    assert all("statut" not in c and "remplace_par" not in c for c in index.chunks)
    index.save(tmp_path / "index")
    run.main([
        "--dense", "reg", "--hypothesis", "mêmes scores que la baseline",
        "--index-dir", str(tmp_path / "index"), "--experiments-dir", str(tmp_path / "exp"),
    ])  # fmt: skip
    new = json.loads((tmp_path / "exp" / "reg" / "metrics.json").read_text(encoding="utf-8"))
    old = json.loads(BASELINE.read_text(encoding="utf-8"))
    for key in ("recall@5", "recall@10", "mrr"):
        assert new["global"][key] == pytest.approx(old["global"][key], abs=1e-9)
