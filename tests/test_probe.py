"""Tests de `probe`, la sonde de diagnostic en ligne de commande (ticket 03 de la phase 3)."""
import json
from pathlib import Path

from src.probe import main

INVENTORY = Path(__file__).resolve().parent.parent / "corpus" / "inventaire.csv"


def chunk(unit_id, score, texte_id="LBC-01", articles=(1,)):
    """Un passage factice, sans contenu réglementaire."""
    return {
        "chunk_id": f"c-{unit_id}", "unit_id": unit_id, "texte_id": texte_id, "articles": list(articles),
        "parties": ["dispositif"], "texte": f"passage factice {unit_id}", "citable": True,
        "score": score,
    }  # fmt: skip


def fake_search(question, k):
    return [chunk("U1", 0.91), chunk("U2", 0.82)]


def run_probe(args, capsys, search=fake_search, llm=lambda prompt: "Phrase factice [1].", **kw):
    code = main(args, search=search, llm=llm, inventory=INVENTORY, **kw)
    return code, capsys.readouterr()


# 1. Affichage des étapes, de la sortie du LLM, de l'enveloppe, du refus et des durées
def test_probe_shows_candidates_raw_llm_output_envelope_refusal_and_stage_durations(capsys):
    code, captured = run_probe(["MA-QUESTION"], capsys, llm=lambda prompt: "Sortie brute [1].")
    out = captured.out
    assert code == 0
    assert "MA-QUESTION" in out
    assert "U1" in out and "0.91" in out and "U2" in out and "0.82" in out  # candidats et scores
    assert "Sortie brute [1]." in out  # sortie brute du LLM
    assert '"refus"' in out  # enveloppe
    assert "Motif de refus : aucun" in out
    assert "dense" in out and "generation" in out  # une durée par étape
    assert " ms" in out


# 2. Disposition attendue
def test_probe_fails_when_expected_disposition_is_not_among_the_candidates(capsys):
    code, captured = run_probe(["Q", "--expect", "U9"], capsys)
    assert code == 1
    assert "U9" in captured.err


def test_probe_succeeds_when_expected_disposition_is_among_the_candidates(capsys):
    code, _ = run_probe(["Q", "--expect", "U2"], capsys)
    assert code == 0


# 3. Trace dans un fichier choisi, journal de la ligne de commande intact
def test_probe_writes_trace_to_chosen_file_and_leaves_cli_journal_untouched(
    capsys, tmp_path, monkeypatch
):
    import src.generation.answer as answer_module

    cli_journal = tmp_path / "cli.jsonl"
    monkeypatch.setattr(answer_module, "TRACE_PATH", cli_journal)
    chosen = tmp_path / "sous-dossier" / "diagnostic.jsonl"
    code, _ = run_probe(["MA-QUESTION", "--trace", str(chosen)], capsys)
    assert code == 0
    lines = chosen.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["question"] == "MA-QUESTION"
    assert not cli_journal.exists()


# 4. Arrêt avant le LLM
def test_probe_no_llm_option_shows_candidates_without_calling_the_llm(capsys):
    def forbidden_llm(prompt):
        raise AssertionError("le LLM ne doit pas être appelé")

    code, captured = run_probe(["Q", "--no-llm"], capsys, llm=forbidden_llm)
    assert code == 0
    assert "U1" in captured.out and "0.91" in captured.out
    assert "sortie brute du LLM" not in captured.out


# 5. Contrôle de l'environnement au départ
def probe_real_mode(capsys, tmp_path, index_exists, list_models):
    """Mode réel (ni recherche ni LLM injectés) avec un index et un `ollama list` factices."""
    index_dir = tmp_path / "index"
    if index_exists:
        index_dir.mkdir()
        (index_dir / "meta.json").write_text("{}", encoding="utf-8")
    code = main(["Q"], inventory=INVENTORY, index_dir=index_dir, list_models=list_models)
    return code, capsys.readouterr().err


def test_probe_without_index_says_how_to_build_it(capsys, tmp_path):
    code, err = probe_real_mode(capsys, tmp_path, False, lambda: ["bge-m3:latest", "qwen2.5:3b"])
    assert code == 2
    assert "index absent" in err
    assert "python -m src.retrieval.index build --chunking dispositions --cleaning" in err


def test_probe_without_ollama_says_how_to_start_it(capsys, tmp_path):
    def ollama_down():
        raise ConnectionError("refusé")

    code, err = probe_real_mode(capsys, tmp_path, True, ollama_down)
    assert code == 2
    assert "ollama serve" in err
    assert "index absent" not in err


def test_probe_with_missing_model_says_which_model_to_pull(capsys, tmp_path):
    code, err = probe_real_mode(capsys, tmp_path, True, lambda: ["bge-m3:latest"])
    assert code == 2
    assert "ollama pull qwen2.5:3b" in err
    assert "index absent" not in err


# Corrections d'audit, tour 1
def stale_index_search(*args, **kwargs):
    raise SystemExit("index périmé : pages.jsonl modifié depuis le build")


def half_built_index_search(*args, **kwargs):
    raise FileNotFoundError("chunks.jsonl")


def test_probe_stale_index_gives_exit_code_2_with_message_on_stderr(capsys, tmp_path, monkeypatch):
    import src.probe as probe_module

    monkeypatch.setattr(probe_module, "default_search", stale_index_search)
    code, err = probe_real_mode(capsys, tmp_path, True, lambda: ["bge-m3:latest", "qwen2.5:3b"])
    assert code == 2
    assert "index périmé" in err


def test_probe_half_built_index_gives_exit_code_2_without_python_traceback(capsys, tmp_path, monkeypatch):
    import src.probe as probe_module

    monkeypatch.setattr(probe_module, "default_search", half_built_index_search)
    code, err = probe_real_mode(capsys, tmp_path, True, lambda: ["bge-m3:latest", "qwen2.5:3b"])
    assert code == 2
    assert "chunks.jsonl" in err and "Traceback" not in err


def test_probe_no_llm_with_trace_writes_a_search_only_trace(capsys, tmp_path):
    chosen = tmp_path / "recherche.jsonl"
    code, _ = run_probe(["MA-QUESTION", "--no-llm", "--trace", str(chosen)], capsys)
    assert code == 0
    trace = json.loads(chosen.read_text(encoding="utf-8"))
    assert trace["question"] == "MA-QUESTION"
    assert "inventory_sha" in trace["versions"]
    assert [c["unit_id"] for c in trace["stages"][0]["candidates"]] == ["U1", "U2"]
    assert trace["stages"][0]["candidates"][0]["scores"] == {"dense": 0.91}
    assert trace["prompt"] is None and trace["sortie_llm"] is None
    assert not trace.get("enveloppe")


def ten_passages(question, k):
    return [chunk(f"U{i}", 1 - i / 100) for i in range(1, 11)][:k]


def test_probe_k_option_shows_ranks_beyond_the_default_five(capsys):
    code, _ = run_probe(["Q", "--expect", "U7", "--no-llm"], capsys, search=ten_passages)
    assert code == 1
    code, _ = run_probe(["Q", "--expect", "U7", "--no-llm", "--k", "10"], capsys, search=ten_passages)
    assert code == 0


def test_probe_says_llm_was_not_called_when_threshold_refuses(capsys):
    def low_scores(question, k):
        return [chunk("U1", 0.1)]

    code, captured = run_probe(["Q"], capsys, search=low_scores)
    assert "(LLM non appelé : refus par seuil)" in captured.out
    assert "None" not in captured.out.split("== sortie brute du LLM ==")[1].split("== enveloppe ==")[0]


def test_probe_k_option_also_applies_when_the_llm_is_called(capsys):
    code, captured = run_probe(["Q", "--expect", "U7", "--k", "10"], capsys, search=ten_passages)
    assert code == 0
    assert "U10" in captured.out


# Attendus au format du jeu (`texte_id:article`) : comparaison au niveau de l'article
def article_search(question, k):
    return [chunk("U1", 0.91), chunk("U2", 0.82, articles=(2, 3))]


def absent_line(err):
    """La seule ligne qui nomme les attendus manquants (la ligne des formats contient des exemples)."""
    return [line for line in err.splitlines() if "absente" in line][0]


def test_probe_expect_text_and_article_succeeds_and_gives_the_rank_of_the_covering_passage(capsys):
    code, captured = run_probe(["Q", "--expect", "LBC-01:3", "--no-llm"], capsys, search=article_search)
    assert code == 0
    assert "LBC-01:3" in captured.out and "rang 2" in captured.out


def test_probe_expect_text_and_article_fails_and_names_the_missing_pair_when_no_passage_covers_it(capsys):
    code, captured = run_probe(["Q", "--expect", "LBC-01:4", "--no-llm"], capsys, search=article_search)
    assert code == 1
    assert "LBC-01:4" in captured.err


def test_probe_expect_same_article_number_in_another_text_does_not_count(capsys):
    def other_text_7(question, k):
        return [chunk("U1", 0.91, texte_id="LBC-02", articles=(7,))]

    code, captured = run_probe(["Q", "--expect", "LBC-01:7", "--no-llm"], capsys, search=other_text_7)
    assert code == 1
    assert "LBC-01:7" in absent_line(captured.err)


def many_articles_search(question, k):
    return [chunk("U1", 0.91, articles=(2,)), chunk("U2", 0.82, articles=(3, 4))]


def test_probe_expect_several_pairs_succeeds_only_when_all_are_found(capsys):
    code, _ = run_probe(["Q", "--expect", "LBC-01:2 ; LBC-01:3", "--no-llm"], capsys, search=many_articles_search)
    assert code == 0


def test_probe_expect_several_pairs_lists_found_with_rank_and_missing_on_failure(capsys):
    code, captured = run_probe(
        ["Q", "--expect", "LBC-01:2 ; LBC-01:3 ; LBC-01:58", "--no-llm"], capsys, search=many_articles_search
    )
    assert code == 1
    assert "LBC-01:2 (rang 1)" in captured.err and "LBC-01:3 (rang 2)" in captured.err
    line = absent_line(captured.err)
    assert "LBC-01:58" in line and "LBC-01:2" not in line and "LBC-01:3" not in line


def test_probe_expect_unit_id_in_colon_form_still_works_as_exact_unit_id(capsys):
    def with_colon_ids(question, k):
        return [chunk("LBC-01:art-3", 0.9)]

    code, _ = run_probe(["Q", "--expect", "LBC-01:art-3", "--no-llm"], capsys, search=with_colon_ids)
    assert code == 0
    code, _ = run_probe(["Q", "--expect", "LBC-01:art-4", "--no-llm"], capsys, search=with_colon_ids)
    assert code == 1


def test_probe_expect_failure_recalls_both_accepted_formats_with_an_example_each(capsys):
    code, captured = run_probe(["Q", "--expect", "LBC-01:99", "--no-llm"], capsys, search=article_search)
    assert code == 1
    assert "LBC-01:art-3" in captured.err and "LBC-01:3 ; LBC-01:58" in captured.err


def test_probe_expect_accepts_semicolons_without_surrounding_spaces(capsys):
    for value in ("LBC-01:2;LBC-01:3", "LBC-01:2 ;LBC-01:3", " LBC-01:2 ;  LBC-01:3 "):
        code, _ = run_probe(["Q", "--expect", value, "--no-llm"], capsys, search=many_articles_search)
        assert code == 0, value


def test_probe_expect_exact_unit_id_does_not_read_the_articles_of_the_candidates(capsys):
    def odd_articles(question, k):
        return [chunk("U1", 0.9, articles=("pas un entier",))]

    code, captured = run_probe(["Q", "--expect", "U9", "--no-llm"], capsys, search=odd_articles)
    assert code == 1  # absent, sans TypeError : les articles ne servent qu'au format texte:article
    assert "U9" in absent_line(captured.err)


def test_probe_format_option_asks_the_json_prompt_and_reads_the_json_output(capsys):
    output = '{"abstention": false, "affirmations": [{"texte": "Phrase A.", "passages": [1]}]}'
    code, captured = run_probe(["Q", "--format", "json"], capsys, llm=lambda prompt: output)
    assert code == 0
    assert '"texte": "Phrase A [1]."' in captured.out


# Ticket 07 : le modèle de réponse est un paramètre `--model`
def probe_with_model(tmp_path, args, installed, monkeypatch=None):
    """Sonde avec recherche factice et LLM non injecté (Ollama factice) : rend (code, fichier de trace)."""
    index_dir = tmp_path / "index"
    index_dir.mkdir(exist_ok=True)
    (index_dir / "meta.json").write_text("{}", encoding="utf-8")
    trace = tmp_path / "trace.jsonl"
    code = main(
        ["Q", "--trace", str(trace), *args], search=fake_search, inventory=INVENTORY,
        index_dir=index_dir, list_models=lambda: installed,
    )
    return code, trace


def test_probe_model_option_is_the_one_asked_of_ollama_and_named_in_the_trace(tmp_path, monkeypatch):
    import ollama

    asked = []
    monkeypatch.setattr(
        ollama, "generate", lambda model, prompt, options=None, **extra: asked.append(model) or {"response": "Phrase [1]."}
    )
    code, trace = probe_with_model(tmp_path, ["--model", "modele-factice:7b"], ["bge-m3:latest", "modele-factice:7b"])
    assert code == 0 and asked == ["modele-factice:7b"]
    assert json.loads(trace.read_text(encoding="utf-8"))["versions"]["llm_model"] == "modele-factice:7b"


def test_probe_with_a_model_absent_from_ollama_exits_2_with_the_pull_command(tmp_path, capsys):
    code, _ = probe_with_model(tmp_path, ["--model", "modele-absent:9b"], ["bge-m3:latest", "qwen2.5:3b"])
    assert code == 2
    err = capsys.readouterr().err
    assert "ollama pull modele-absent:9b" in err and "Traceback" not in err


def test_probe_model_without_a_tag_is_named_latest_in_the_trace(tmp_path, monkeypatch):
    import ollama

    monkeypatch.setattr(ollama, "generate", lambda **kw: {"response": "Phrase [1]."})
    code, trace = probe_with_model(tmp_path, ["--model", "modele-a"], ["bge-m3:latest", "modele-a:latest"])
    assert code == 0
    assert json.loads(trace.read_text(encoding="utf-8"))["versions"]["llm_model"] == "modele-a:latest"
