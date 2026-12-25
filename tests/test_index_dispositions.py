"""Tests de la construction de l'index par disposition (`src/retrieval/index.py`, ticket 03).

Embedding factice et mini-corpus fabriqué dans `tmp_path` : ni Ollama ni `corpus/processed`.
"""
import json

import numpy as np
import pytest

from src.ingest.cleaning import rules_sha
from src.retrieval import index as index_module
from src.retrieval.index import build_corpus_index, load

HEADER = "id,emetteur,type,numero,date_adoption,assujettis,nb_articles\n"
GOOD = "Article premier. - Objet\nx\nArticle 2. - Champ\ny\n"
MISSING_3 = "Article premier. - A\nx\nArticle 2. - B\ny\nArticle 4. - D\nz\n"


def fake_embed(texts):
    return np.ones((len(texts), 4))


def make_corpus(root, texts: dict[str, tuple[str, int]]):
    """Écrit `corpus/processed/<id>/pages.jsonl` et `corpus/inventaire.csv` sous `root`."""
    rows = ""
    for texte_id, (body, nb_articles) in texts.items():
        directory = root / "corpus" / "processed" / texte_id
        directory.mkdir(parents=True)
        page = {"texte_id": texte_id, "page": 1, "text": body, "ocr": False}
        (directory / "pages.jsonl").write_text(json.dumps(page) + "\n", encoding="utf-8")
        rows += f"{texte_id},Émetteur,loi,1,2020-01-01,banques,{nb_articles}\n"
    (root / "corpus" / "inventaire.csv").write_text(HEADER + rows, encoding="utf-8")
    return root / "corpus" / "processed", root / "corpus" / "inventaire.csv"


# 10. Index par disposition
def test_dispositions_build_skips_and_names_a_text_failing_the_structure_check(tmp_path, capsys):
    processed, inventory = make_corpus(tmp_path, {"T-01": (GOOD, 2), "T-02": (MISSING_3, 4)})
    index = build_corpus_index(processed, inventory, fake_embed, "fake", chunking="dispositions")
    assert [c["chunk_id"] for c in index.chunks] == ["T-01:art-1#1", "T-01:art-2#1"]
    assert index.chunking == {"strategy": "dispositions"}
    message = capsys.readouterr().out
    assert "T-02" in message and "manquant : 3" in message
    assert "T-01" not in message


def test_skipped_text_and_its_report_are_recorded_in_meta_json_only_when_there_is_one(tmp_path):
    processed, inventory = make_corpus(tmp_path, {"T-01": (GOOD, 2), "T-02": (MISSING_3, 4)})
    index = build_corpus_index(
        processed, inventory, fake_embed, "fake", chunking="dispositions", log=lambda m: None
    )
    index.save(tmp_path / "idx")
    meta = json.loads((tmp_path / "idx" / "meta.json").read_text(encoding="utf-8"))
    assert list(meta["skipped"]) == ["T-02"]
    assert any("manquant : 3" in line for line in meta["skipped"]["T-02"])
    assert load(tmp_path / "idx", fake_embed, "fake").skipped == meta["skipped"]
    # Aucun texte sauté : la clé n'existe pas.
    processed, inventory = make_corpus(tmp_path / "ok", {"T-01": (GOOD, 2)})
    build_corpus_index(processed, inventory, fake_embed, "fake", chunking="dispositions").save(
        tmp_path / "idx-ok"
    )
    assert "skipped" not in json.loads((tmp_path / "idx-ok" / "meta.json").read_text("utf-8"))


def test_chunk_longer_than_8000_characters_is_reported_with_its_id_and_length(tmp_path):
    long_article = "Article 3. - Champ d'application\n" + "x" * 8000 + "\n"
    processed, inventory = make_corpus(tmp_path, {"T-01": (GOOD + long_article, 3)})
    messages = []
    build_corpus_index(
        processed, inventory, fake_embed, "fake", chunking="dispositions", log=messages.append
    )
    (warning,) = messages  # seul le chunk trop long est signalé
    assert "T-01:art-3#1" in warning and str(len(long_article)) in warning


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Mini-projet : `ROOT` pointe sur `tmp_path` ; embedding et digest factices."""
    make_corpus(tmp_path, {"T-01": (GOOD, 2)})
    monkeypatch.setattr(index_module, "ROOT", tmp_path)
    monkeypatch.setattr(index_module, "ollama_embed", lambda model: fake_embed)
    monkeypatch.setattr(index_module, "embedding_digest", lambda model: "d1")
    return tmp_path


def meta_of(directory) -> dict:
    return json.loads((directory / "meta.json").read_text(encoding="utf-8"))


def test_cli_dispositions_writes_to_its_own_directory_and_leaves_the_baseline_alone(project):
    index_module.main(["build", "--chunking", "dispositions"])
    assert meta_of(project / "indexes" / "bge-m3-dispositions")["chunking"] == {
        "strategy": "dispositions"
    }
    assert not (project / "indexes" / "bge-m3").exists()


def test_cli_default_stays_the_fixed_size_baseline_in_the_baseline_directory(project):
    index_module.main(["build"])
    assert meta_of(project / "indexes" / "bge-m3")["chunking"] == {
        "strategy": "fixed", "size": 1000, "overlap": 200,
    }  # fmt: skip
    assert not (project / "indexes" / "bge-m3-dispositions").exists()


# 06. Nettoyage (point 5)

NUMBERED = "Article premier. - Objet\nx\n12\nArticle 2. - Champ\ny\n"


def test_cleaning_is_applied_before_chunking_and_recorded_in_the_chunking_description(tmp_path):
    processed, inventory = make_corpus(tmp_path, {"T-01": (NUMBERED, 2)})
    index = build_corpus_index(
        processed, inventory, fake_embed, "fake", chunking="dispositions",
        cleaning=["page_numbers"],
    )  # fmt: skip
    assert all("\n12\n" not in c["texte"] for c in index.chunks)
    assert index.chunking == {
        "strategy": "dispositions", "cleaning": ["page_numbers"], "cleaning_sha": rules_sha(),
    }  # fmt: skip


def test_without_cleaning_the_chunks_and_description_are_those_of_run_05(tmp_path):
    processed, inventory = make_corpus(tmp_path, {"T-01": (NUMBERED, 2)})
    index = build_corpus_index(processed, inventory, fake_embed, "fake", chunking="dispositions")
    assert any("\n12\n" in c["texte"] for c in index.chunks)
    assert index.chunking == {"strategy": "dispositions"}


def test_cli_cleaning_enables_every_rule_and_writes_to_its_own_directory(project):
    index_module.main(["build", "--chunking", "dispositions", "--cleaning"])
    out = project / "indexes" / "bge-m3-dispositions-nettoyage"
    assert meta_of(out)["chunking"] == {
        "strategy": "dispositions", "cleaning": ["page_numbers", "letterhead"],
        "cleaning_sha": rules_sha(),
    }  # fmt: skip
    assert not (project / "indexes" / "bge-m3-dispositions").exists()
