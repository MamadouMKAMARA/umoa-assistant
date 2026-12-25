"""Tests du run de réponse (`src/eval/answers.py`, ticket 10) : recherche et LLM factices."""
import csv
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from src.eval.questions import load_questions
from src.eval.answers import calibrate_threshold, citation_checks, main, metrics_from_traces
from conftest import ENVELOPE_KEYS, ollama_has_qwen

from src.generation.answer import INSTRUCTION, REFERENCE_INDEX_DIR
from src.generation.answer import main as answer_main


# Point 5 : seuil = plus petit meilleur score - 0,01, arrondi vers le bas au centième
def test_threshold_is_the_smallest_best_score_minus_a_hundredth_rounded_down_to_the_hundredth():
    assert calibrate_threshold([0.9, 0.5371, 0.7]) == 0.52  # 0,5271 -> 0,52


def test_threshold_has_no_float_error_when_the_minimum_minus_a_hundredth_is_exactly_a_hundredth():
    assert calibrate_threshold([0.53, 0.8]) == 0.52
    assert calibrate_threshold([0.29]) == 0.28  # 0,29 * 100 = 28,999999999999996 en flottant


def test_threshold_of_an_empty_list_is_an_error():
    with pytest.raises(ValueError):
        calibrate_threshold([])


# Points 7 et 8 : run complet avec recherche et LLM factices
INVENTORY = Path(__file__).resolve().parent.parent / "corpus" / "inventaire.csv"
NO_ANSWER = "aucune disposition pertinente"


def passage(score, n=1):
    """Un passage citable factice (texte LBC-01, présent dans l'inventaire)."""
    return {
        "chunk_id": f"c{n}", "unit_id": f"U{n}", "texte_id": "LBC-01", "articles": [n],
        "parties": ["dispositif"], "texte": f"passage {n}", "citable": True, "score": score,
    }  # fmt: skip


def write_questions(path, rows):
    """`rows` : (id, attendus). L'énoncé est « question <id> »."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "attendus", "type_question", "difficulte"])
        for qid, expected in rows:
            writer.writerow([qid, f"question {qid}", expected, "simple", "facile"])


class Counter:
    """Horloge factice : chaque lecture avance de 0,5 s."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.5
        return self.now


def run_answers(tmp_path, rows, found, outputs, *extra, run_id="r1"):
    """Lance `main` ; `found[id]` = passages de la recherche, `outputs[id]` = sortie du LLM."""
    questions = tmp_path / "questions.csv"
    write_questions(questions, rows)
    asked = []

    def search(question, k):
        return found[question.split()[-1]]

    def llm(prompt):
        qid = prompt.rsplit("question ", 1)[1]
        asked.append(qid)
        return outputs[qid]

    llm.model_name = "llm-factice"
    main(
        [run_id, "--hypothesis", "H", "--experiments-dir", str(tmp_path / "exp"), *extra],
        search=search, llm=llm, inventory=INVENTORY, questions=questions,
        clock=Counter(), git=("abc1234", False),
    )  # fmt: skip
    return tmp_path / "exp" / run_id, asked


def test_metrics_match_hand_computed_numbers_on_four_questions_one_to_refuse(tmp_path):
    # Seuil 0,5. Q1 répondue (2 marqueurs valides), Q2 répondue (2 marqueurs dont [9] invalide),
    # Q3 a une réponse mais son meilleur score 0,3 est sous le seuil (refus à tort, 0 marqueur),
    # Q4 est à refuser mais répondue (1 marqueur valide).
    run_dir, asked = run_answers(
        tmp_path,
        [("Q1", "LBC-01:1"), ("Q2", "LBC-01:2"), ("Q3", "LBC-01:3"), ("Q4", "")],
        {"Q1": [passage(0.9), passage(0.8, 2)], "Q2": [passage(0.7)], "Q3": [passage(0.3)],
         "Q4": [passage(0.6)]},
        {"Q1": "A [1]. B [2].", "Q2": "C [1]. D [9].", "Q4": "E [1]."},
        "--threshold", "0.5",
    )  # fmt: skip
    assert asked == ["Q1", "Q2", "Q4"]  # le LLM n'a pas vu Q3
    reponse = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["reponse"]
    assert reponse["n_questions"] == 4 and reponse["a_refuser"] == 1
    assert (reponse["refus_corrects"], reponse["refus_a_tort"], reponse["reponses_a_tort"]) == (0, 1, 1)
    assert reponse["refus_par_motif"] == {NO_ANSWER: 1}
    assert (reponse["marqueurs_emis"], reponse["marqueurs_valides"]) == (5, 4)
    assert reponse["part_citations_valides"] == pytest.approx(4 / 5)
    assert reponse["generation_ms"] == {"median": 500.0, "p95": 500.0}  # 3 appels, 0,5 s chacun
    rows = list(csv.DictReader(open(run_dir / "per_question.csv", encoding="utf-8")))
    assert [(r["id"], r["a_refuser"], r["refus"], r["motif"], r["marqueurs"], r["marqueurs_valides"])
            for r in rows] == [
        ("Q1", "non", "non", "", "2", "2"), ("Q2", "non", "non", "", "2", "1"),
        ("Q3", "non", "oui", NO_ANSWER, "0", "0"), ("Q4", "oui", "non", "", "1", "1"),
    ]  # fmt: skip


def test_a_threshold_refusal_on_the_question_to_refuse_is_correct_and_motives_are_counted(tmp_path):
    # Q1 répondue ; Q2 : [9] hors contexte -> « citations invalides » ; Q3 : sortie vide ->
    # « réponse vide » ; Q4 à refuser, score 0,3 sous le seuil -> refus correct.
    run_dir, asked = run_answers(
        tmp_path,
        [("Q1", "LBC-01:1"), ("Q2", "LBC-01:2"), ("Q3", "LBC-01:3"), ("Q4", "")],
        {"Q1": [passage(0.9)], "Q2": [passage(0.8)], "Q3": [passage(0.7)], "Q4": [passage(0.3)]},
        {"Q1": "A [1].", "Q2": "B [9].", "Q3": ""},
        "--threshold", "0.5",
    )  # fmt: skip
    reponse = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["reponse"]
    assert (reponse["refus_corrects"], reponse["refus_a_tort"], reponse["reponses_a_tort"]) == (1, 2, 0)
    assert reponse["refus_par_motif"] == {NO_ANSWER: 1, "citations invalides": 1, "réponse vide": 1}
    assert (reponse["marqueurs_emis"], reponse["marqueurs_valides"]) == (2, 1)
    assert reponse["part_citations_valides"] == 0.5
    assert "Q4" not in asked


def test_the_share_of_valid_citations_is_none_when_no_marker_was_emitted(tmp_path):
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1")], {"Q1": [passage(0.9)]}, {"Q1": "Je ne sais pas."},
        "--threshold", "0.5",
    )  # fmt: skip
    reponse = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["reponse"]
    assert reponse["part_citations_valides"] is None
    assert reponse["refus_par_motif"] == {"abstention du LLM": 1}


# Point 6 : le seuil est écrit dans config.yaml, noté provisoire
def test_config_records_the_threshold_as_provisional_with_llm_model_and_prompt_fingerprint(tmp_path):
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1")], {"Q1": [passage(0.9)]}, {"Q1": "A [1]."},
        "--threshold", "0.5",
    )  # fmt: skip
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["refusal"]["threshold"] == 0.5 and config["refusal"]["provisoire"] is True
    assert "seuil" in config["refusal"]["rule"] or "score" in config["refusal"]["rule"]
    assert config["llm_model"] == "llm-factice"
    assert config["prompt_sha"] == hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest()
    assert config["hypothesis"] == "H" and config["k"] == 5
    assert config["git_commit"] == "abc1234" and config["git_dirty"] is False


def test_without_threshold_option_the_run_uses_the_module_constant(tmp_path, monkeypatch):
    from src.generation import answer as module

    monkeypatch.setattr(module, "REFUSAL_THRESHOLD", 0.5)
    run_dir, asked = run_answers(
        tmp_path, [("Q1", "LBC-01:1")], {"Q1": [passage(0.3)]}, {"Q1": "A [1]."}
    )
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["refusal"]["threshold"] == 0.5 and asked == []


# Calibrage : le seuil vient des questions qui ont une réponse, pas de celle à refuser
def test_calibrate_sets_the_threshold_from_the_answerable_questions_only(tmp_path):
    # Meilleurs scores : Q1 0,9 ; Q2 0,5371 ; Q3 (à refuser) 0,2 -> ignoré. Seuil 0,52.
    run_dir, asked = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "LBC-01:2"), ("Q3", "")],
        {"Q1": [passage(0.9)], "Q2": [passage(0.5371)], "Q3": [passage(0.2)]},
        {"Q1": "A [1].", "Q2": "B [1]."},
        "--calibrate",
    )  # fmt: skip
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["refusal"]["threshold"] == 0.52 and config["refusal"]["provisoire"] is True
    assert "0,01" in config["refusal"]["rule"]
    assert asked == ["Q1", "Q2"]  # Q3 refusée par le seuil calibré, sans LLM


# Point 8 : règles du run
def test_the_run_refuses_to_start_without_a_hypothesis(tmp_path):
    with pytest.raises(SystemExit):
        main(["r1", "--experiments-dir", str(tmp_path)], search=lambda q, k: [], llm=lambda p: "")
    assert not (tmp_path / "r1").exists()


def test_the_run_refuses_an_existing_run_directory_and_leaves_it_untouched(tmp_path):
    (tmp_path / "exp" / "r1").mkdir(parents=True)
    (tmp_path / "exp" / "r1" / "metrics.json").write_text("ancien", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_answers(tmp_path, [("Q1", "LBC-01:1")], {"Q1": [passage(0.9)]}, {"Q1": "A [1]."})
    assert (tmp_path / "exp" / "r1" / "metrics.json").read_text(encoding="utf-8") == "ancien"


def test_traces_keep_one_envelope_and_the_raw_llm_output_per_question(tmp_path):
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "LBC-01:2")],
        {"Q1": [passage(0.9)], "Q2": [passage(0.1)]}, {"Q1": "A [1]."}, "--threshold", "0.5",
    )  # fmt: skip
    first, second = [json.loads(line) for line in (run_dir / "traces.jsonl").read_text("utf-8").splitlines()]
    assert first["id"] == "Q1" and first["sortie_llm"] == "A [1]." and first["enveloppe"]["refus"]["oui"] is False
    assert second["sortie_llm"] is None and second["enveloppe"]["refus"]["motif"] == NO_ANSWER
    assert second["enveloppe"]["verification"]["seuil"] == {"meilleur_score": 0.1, "seuil": 0.5}


# Audit, constat 1 : un fragment fait seulement de marqueurs et un passage non citable comptent
def test_markers_of_an_empty_answer_and_of_a_non_citable_passage_are_counted(tmp_path):
    non_citable = {**passage(0.8, 2), "citable": False}
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "LBC-01:2")],
        {"Q1": [passage(0.9)], "Q2": [passage(0.8), non_citable]},
        {"Q1": "[1]", "Q2": "A [1]. B [2]."}, "--threshold", "0.5",
    )  # fmt: skip
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["reponse"]
    assert metrics["refus_par_motif"] == {"oubli de citer": 1}
    assert (metrics["marqueurs_emis"], metrics["marqueurs_valides"]) == (3, 2)


def test_threshold_calibration_ignores_nan_scores():
    nan = float("nan")
    assert calibrate_threshold([nan, 0.53, 0.8]) == 0.52
    with pytest.raises(ValueError):
        calibrate_threshold([nan])


def test_correct_refusals_are_also_counted_by_motive(tmp_path):
    # Q3 à refuser, refusée par le LLM (abstention) ; Q4 à refuser, refusée par le seuil ;
    # Q1 avec réponse, refusée à tort (abstention) : ne compte pas parmi les refus corrects.
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q3", ""), ("Q4", "")],
        {"Q1": [passage(0.9)], "Q3": [passage(0.8)], "Q4": [passage(0.1)]},
        {"Q1": "Je ne sais pas.", "Q3": "Je ne sais pas."}, "--threshold", "0.5",
    )  # fmt: skip
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["reponse"]
    assert metrics["refus_corrects_par_motif"] == {"abstention du LLM": 1, NO_ANSWER: 1}
    assert metrics["refus_par_motif"] == {"abstention du LLM": 2, NO_ANSWER: 1}


def test_a_run_without_any_threshold_says_so_and_is_not_marked_provisional(tmp_path, monkeypatch):
    from src.generation import answer as module

    monkeypatch.setattr(module, "REFUSAL_THRESHOLD", None)
    run_dir, _ = run_answers(tmp_path, [("Q1", "LBC-01:1")], {"Q1": [passage(0.9)]}, {"Q1": "A [1]."})
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["refusal"] == {"threshold": None, "rule": "aucun seuil"}


# Audit, constats 2 et 3 : traces.jsonl suit la trace de D-017 (point 5), config.yaml décrit tout le run
def test_each_trace_line_follows_the_cli_trace_with_the_question_id(tmp_path):
    from src.registry import load_registry
    from src.trace import VERSION_KEYS

    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "LBC-01:2")],
        {"Q1": [passage(0.9)], "Q2": [passage(0.1)]}, {"Q1": "A [1]."}, "--threshold", "0.5",
    )  # fmt: skip
    first, second = [json.loads(x) for x in (run_dir / "traces.jsonl").read_text("utf-8").splitlines()]
    assert first["schema_version"] == 2 and first["id"] == "Q1" and first["question"] == "question Q1"
    assert first["trace_id"] == first["enveloppe"]["trace_id"] != second["trace_id"]
    versions = first["versions"]
    assert set(versions) == set(VERSION_KEYS) | {"llm_model"}
    assert versions["git_commit"] == "abc1234" and versions["git_dirty"] is False
    assert versions["inventory_sha"] == load_registry(INVENTORY).sha256
    assert versions["llm_model"] == "llm-factice" and len(versions["config_sha"]) == 64
    assert versions["prompt_sha"] == hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest()
    assert versions["index_sha"] is None and versions["embedding_model"] is None  # recherche injectée
    assert [s["name"] for s in first["stages"]] == ["dense", "generation"]
    assert first["stages"][0]["candidates"][0]["scores"] == {"dense": 0.9}
    assert first["prompt"].endswith("Question : question Q1") and first["sortie_llm"] == "A [1]."
    assert first["refus"] == {"oui": False, "motif": None} and first["retour"] is None
    assert first["verification"] == first["enveloppe"]["verification"]
    assert second["prompt"] is None and second["sortie_llm"] is None
    assert [s["name"] for s in second["stages"]] == ["dense"]  # pas de génération
    assert second["refus"]["motif"] == NO_ANSWER
    assert second["verification"]["seuil"] == {"meilleur_score": 0.1, "seuil": 0.5}


def test_config_describes_index_inventory_pipeline_and_llm_options(tmp_path):
    from src.generation.answer import LLM_OPTIONS
    from src.registry import load_registry

    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1")], {"Q1": [passage(0.9)]}, {"Q1": "A [1]."}, "--threshold", "0.5"
    )
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["inventory_sha"] == load_registry(INVENTORY).sha256
    assert (config["index_sha"], config["embedding_model"], config["embedding_digest"]) == (None,) * 3
    assert config["pipeline"] == {"retrievers": ["dense"], "fusion": "none", "reranker": "none"}
    assert config["llm_options"] == LLM_OPTIONS == {"temperature": 0, "num_ctx": 8192}
    assert config["k"] == 5


# Point 9 : essai réel, une question par la ligne de commande (sauté sans Ollama, qwen ou index)
@pytest.mark.ollama
@pytest.mark.skipif(not ollama_has_qwen(), reason="Ollama ou qwen2.5:3b absent")
@pytest.mark.skipif(not (REFERENCE_INDEX_DIR / "meta.json").exists(), reason="index de référence absent")
def test_real_question_through_the_reference_index_and_qwen_gives_an_envelope_and_a_trace_line(tmp_path):
    trace_path = tmp_path / "t.jsonl"
    answer_main(
        ["À partir de quel montant un casino doit-il vérifier l'identité d'un joueur ?"],
        trace_path=trace_path,
    )
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    envelope = json.loads(lines[0])["enveloppe"]
    assert set(envelope) == ENVELOPE_KEYS
    assert envelope["refus"]["oui"] or envelope["affirmations"]


# Ticket 05 (phase 3) : latence par étape, empreinte de la machine, option --jeu
def test_answers_metrics_give_p50_and_p95_per_stage_and_the_machine(tmp_path):
    # Compteur : chaque lecture d'horloge avance de 0,5 s ; la recherche et la génération
    # lisent l'horloge deux fois chacune, donc 500 ms par étape. Q2 est refusée : pas de génération.
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "LBC-01:2")],
        {"Q1": [passage(0.9)], "Q2": [passage(0.1)]}, {"Q1": "A [1]."}, "--threshold", "0.5",
    )  # fmt: skip
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["latency_ms"]) == {"dense", "generation"}
    assert metrics["latency_ms"]["generation"] == {"p50": 500.0, "p95": 500.0, "n": 1}
    assert metrics["latency_ms"]["dense"]["n"] == 2
    assert metrics["machine"]["cpu_model"] == "puce factice"
    assert "reponse" in metrics  # la section existante reste en place


def test_answers_jeu_option_keeps_only_the_questions_of_that_set(tmp_path):
    questions = tmp_path / "questions.csv"
    with open(questions, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "attendus", "type_question", "difficulte", "jeu"])
        writer.writerow(["Q1", "question Q1", "LBC-01:1", "simple", "facile", "reglage"])
        writer.writerow(["Q2", "question Q2", "LBC-01:2", "simple", "facile", "test"])
    asked = []

    def llm(prompt):
        asked.append(prompt.rsplit("question ", 1)[1])
        return "A [1]."

    main(
        ["r1", "--hypothesis", "H", "--threshold", "0.5", "--jeu", "reglage",
         "--experiments-dir", str(tmp_path / "exp")],
        search=lambda question, k: [passage(0.9)], llm=llm, inventory=INVENTORY,
        questions=questions, clock=Counter(), git=("abc1234", False),
    )  # fmt: skip
    assert asked == ["Q1"]
    config = yaml.safe_load((tmp_path / "exp" / "r1" / "config.yaml").read_text(encoding="utf-8"))
    assert config["jeu"] == "reglage"


# Ticket 08, point 6 : le format de sortie est écrit dans config.yaml et change l'empreinte du prompt
def test_the_run_records_the_output_format_and_counts_json_passage_numbers(tmp_path):
    from src.generation.answer import INSTRUCTION_JSON

    output = '{"abstention": false, "affirmations": [{"texte": "A.", "passages": [1]}, {"texte": "B.", "passages": [1]}]}'
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1")], {"Q1": [passage(0.9)]}, {"Q1": output},
        "--threshold", "0.5", "--format", "json",
    )  # fmt: skip
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["output_format"] == "json"
    assert config["prompt_sha"] == hashlib.sha256(INSTRUCTION_JSON.encode("utf-8")).hexdigest()
    reponse = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["reponse"]
    assert (reponse["marqueurs_emis"], reponse["marqueurs_valides"]) == (2, 2)


def test_the_default_format_is_markers_in_the_run_config(tmp_path):
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1")], {"Q1": [passage(0.9)]}, {"Q1": "A [1]."}, "--threshold", "0.5"
    )  # fmt: skip
    assert yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))["output_format"] == "marqueurs"


# Ticket 07 : le modèle de réponse est un paramètre `--model`
def run_with_model(tmp_path, *extra, installed=("qwen2.5:3b",), search=None, run_id="r1"):
    """Run de réponse sans LLM injecté (Ollama factice) ; rend le dossier du run."""
    questions = tmp_path / "questions.csv"
    write_questions(questions, [("Q1", "LBC-01:1")])
    main(
        [run_id, "--hypothesis", "H", "--experiments-dir", str(tmp_path / "exp"), *extra],
        search=search or (lambda q, k: [passage(0.9)]), inventory=INVENTORY, questions=questions,
        clock=Counter(), git=("abc1234", False), list_models=lambda: list(installed),
    )  # fmt: skip
    return tmp_path / "exp" / run_id


@pytest.fixture
def ollama_calls(monkeypatch):
    """Remplace `ollama.generate` : note le modèle demandé, rend une phrase factice (aucun serveur)."""
    import ollama

    asked = []
    monkeypatch.setattr(
        ollama, "generate", lambda model, prompt, options=None, **extra: asked.append(model) or {"response": "A [1]."}
    )
    return asked


def test_the_model_option_is_named_in_the_run_config_and_in_every_trace(tmp_path, ollama_calls):
    run_dir = run_with_model(tmp_path, "--model", "modele-factice:7b", installed=["modele-factice:7b"])
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    trace = json.loads((run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert ollama_calls == ["modele-factice:7b"]
    assert config["llm_model"] == trace["versions"]["llm_model"] == "modele-factice:7b"


def test_two_models_give_two_config_fingerprints_in_the_run_traces(tmp_path, ollama_calls):
    def config_sha_of(model, run_id):
        run_dir = run_with_model(tmp_path, "--model", model, installed=[model], run_id=run_id)
        return json.loads((run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()[0])["versions"]["config_sha"]

    assert config_sha_of("modele-a:1b", "ra") != config_sha_of("modele-b:7b", "rb")
    assert config_sha_of("modele-a:1b", "rc") == config_sha_of("modele-a:1b", "rd")
    assert config_sha_of("modele-a", "re") == config_sha_of("modele-a:latest", "rf")


def test_without_the_model_option_the_run_uses_qwen(tmp_path, ollama_calls):
    run_dir = run_with_model(tmp_path)
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert ollama_calls == ["qwen2.5:3b"] and config["llm_model"] == "qwen2.5:3b"


def test_a_model_absent_from_ollama_exits_2_before_any_search_and_creates_no_run_directory(tmp_path, capsys):
    searched = []

    def search(question, k):
        searched.append(question)
        return [passage(0.9)]

    with pytest.raises(SystemExit) as exit_info:
        run_with_model(tmp_path, "--model", "modele-absent:9b", installed=["autre:1b"], search=search)
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "ollama pull modele-absent:9b" in err and "Traceback" not in err
    assert searched == [] and not (tmp_path / "exp").exists()


def test_a_run_on_the_reference_index_records_its_index_sha_and_embedding_model(tmp_path, monkeypatch):
    from src.eval import answers as answers_module

    index_dir = tmp_path / "index"
    index_dir.mkdir()
    meta = {"chunks_sha": "sha-factice", "model": "embed-factice", "digest": "digest-factice"}
    (index_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(answers_module, "REFERENCE_INDEX_DIR", index_dir)
    monkeypatch.setattr(answers_module, "default_search", lambda **kwargs: (lambda q, k: [passage(0.9)]))
    questions = tmp_path / "questions.csv"
    write_questions(questions, [("Q1", "LBC-01:1")])
    main(
        ["r1", "--hypothesis", "H", "--experiments-dir", str(tmp_path / "exp")],
        llm=lambda prompt: "A [1].", inventory=INVENTORY, questions=questions,
        clock=Counter(), git=("abc1234", False),
    )  # fmt: skip
    config = yaml.safe_load((tmp_path / "exp" / "r1" / "config.yaml").read_text(encoding="utf-8"))
    assert (config["index_sha"], config["embedding_model"], config["embedding_digest"]) == (
        "sha-factice", "embed-factice", "digest-factice",
    )


# Ticket 13 : citations exactes, abrogé non signalé, réponses mixtes (D-049)
def article(unit_id, score=0.9):
    """Un passage citable factice dont `unit_id` a la forme de l'index de référence."""
    text_id = unit_id.split(":")[0]
    return {**passage(score), "chunk_id": f"{unit_id}#1", "unit_id": unit_id, "texte_id": text_id}


def read_run(run_dir):
    """(section `reponse` de metrics.json, lignes de per_question.csv)."""
    reponse = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["reponse"]
    with open(run_dir / "per_question.csv", encoding="utf-8", newline="") as f:
        return reponse, list(csv.DictReader(f))


def test_exact_citation_share_counts_expected_sources_among_cited_ones(tmp_path):
    # Q1 cite l'article attendu et un autre article valide ; Q2 n'a pas d'attendus : hors de la part.
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "")],
        {"Q1": [article("LBC-01:art-1"), article("LBC-01:art-2")], "Q2": [article("LBC-01:art-3")]},
        {"Q1": "A [1]. B [2].", "Q2": "C [1]."},
    )  # fmt: skip
    reponse, rows = read_run(run_dir)
    assert (reponse["sources_citees"], reponse["sources_exactes"]) == (2, 1)
    assert reponse["part_citations_exactes"] == 0.5
    assert list(rows[0])[-4:] == ["sources_citees", "sources_exactes", "abroge_non_signale", "reponse_mixte"]
    assert [(r["sources_citees"], r["sources_exactes"]) for r in rows] == [("2", "1"), ("1", "0")]


def envelope(*unit_ids):
    """Une enveloppe factice réduite à ce que lisent les contrôles de citations."""
    return {
        "refus": {"oui": False, "motif": None}, "texte": "",
        "sources": [{"unit_id": u, "texte_id": u.split(":")[0], "statut": "en vigueur"} for u in unit_ids],
    }  # fmt: skip


def test_an_exact_source_needs_the_same_text_and_article_and_definitions_count():
    expected = {("LBC-01", 2)}
    assert citation_checks(envelope("LBC-02:art-2"), expected)["sources_exactes"] == 0
    assert citation_checks(envelope("LBC-01:art-2:def-58"), expected)["sources_exactes"] == 1
    assert citation_checks(envelope("LBC-01:art-21", "LBC-01:annexe-2"), expected)["sources_exactes"] == 0


def test_a_repealed_text_cited_without_saying_so_is_flagged(tmp_path):
    # LBC-05 est « abrogé » dans corpus/inventaire.csv. Q3 cite un texte en vigueur ; Q4 est un refus.
    run_dir, _ = run_answers(
        tmp_path, [(f"Q{n}", "LBC-05:1") for n in range(1, 5)],
        {"Q1": [article("LBC-05:art-1")], "Q2": [article("LBC-05:art-1")],
         "Q3": [article("LBC-01:art-1")], "Q4": [article("LBC-05:art-1")]},
        {"Q1": "A [1].", "Q2": "Texte ABROGÉE [1].", "Q3": "C [1].", "Q4": "Je ne sais pas."},
    )  # fmt: skip
    reponse, rows = read_run(run_dir)
    assert reponse["abroge_non_signale"] == 1
    assert [r["abroge_non_signale"] for r in rows] == ["oui", "non", "non", "non"]


def test_a_kept_answer_containing_an_abstention_is_counted_as_mixed(tmp_path):
    # Q1 : abstention cachée dans une réponse gardée ; Q2 : réponse ordinaire ; Q3 : vrai refus.
    run_dir, _ = run_answers(
        tmp_path, [(f"Q{n}", "LBC-01:1") for n in range(1, 4)],
        {f"Q{n}": [article("LBC-01:art-1")] for n in range(1, 4)},
        {"Q1": "A [1]. JE NE\u00a0SAÏS   PAS pour le reste.", "Q2": "B [1].", "Q3": "Je ne sais pas."},
    )  # fmt: skip
    reponse, rows = read_run(run_dir)
    assert reponse["reponses_mixtes"] == 1
    assert [r["reponse_mixte"] for r in rows] == ["oui", "non", "non"]
    assert [r["refus"] for r in rows] == ["non", "non", "oui"]


def test_the_share_of_exact_citations_is_none_when_every_question_is_refused(tmp_path):
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "LBC-01:1")],
        {"Q1": [article("LBC-01:art-1")], "Q2": [article("LBC-01:art-1")]},
        {"Q1": "Je ne sais pas.", "Q2": "B."},  # abstention, puis oubli de citer
    )  # fmt: skip
    reponse, _ = read_run(run_dir)
    assert reponse["refus_par_motif"] == {"abstention du LLM": 1, "oubli de citer": 1}
    assert (reponse["sources_citees"], reponse["part_citations_exactes"]) == (0, None)


REFERENCE_TRACES = INVENTORY.parent.parent / "experiments" / "reponse" / "traces.jsonl"


@pytest.mark.skipif(not REFERENCE_TRACES.exists(), reason="traces du run `reponse` non versionnées")
def test_the_reference_answer_run_replayed_from_its_traces_keeps_its_phase_2_metrics():
    traces = [json.loads(line) for line in REFERENCE_TRACES.read_text(encoding="utf-8").splitlines()]
    reponse = metrics_from_traces(traces, load_questions(INVENTORY.parent.parent / "eval" / "questions.csv"))
    # Une valeur à la fois : un échec n'affiche pas le reste de la section.
    markers = (reponse["marqueurs_valides"], reponse["marqueurs_emis"])
    assert markers == (31, 31)
    refused_rightly = (reponse["refus_corrects"], reponse["a_refuser"])
    assert refused_rightly == (2, 2)
    refused_wrongly = (reponse["refus_a_tort"], reponse["n_questions"] - reponse["a_refuser"])
    assert refused_wrongly == (10, 28)


def test_a_malformed_expected_cell_stops_the_run_before_any_search(tmp_path):
    # La cellule fautive est la dernière : sans contrôle préalable, tout le run serait perdu.
    questions = tmp_path / "q.csv"
    write_questions(questions, [("Q1", "LBC-01:1"), ("Q2", "sans-article")])
    searched = []
    with pytest.raises(ValueError, match="couple mal formé"):
        main(
            ["r1", "--hypothesis", "h", "--experiments-dir", str(tmp_path)],
            search=lambda *a, **k: searched.append(a) or [], llm=lambda prompt: "A [1].",
            questions=questions, git=("abc", False), machine={},
        )  # fmt: skip
    assert searched == []
    assert not (tmp_path / "r1").exists()


def test_mixed_answers_are_counted_on_the_same_questions_as_wrongful_refusals(tmp_path):
    # Q2 est à refuser : sa réponse mixte est déjà une « réponse à tort », pas un cas des 28 (D-049).
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "")],
        {q: [article("LBC-01:art-1")] for q in ("Q1", "Q2")},
        {q: "A [1]. Je ne sais pas pour le reste." for q in ("Q1", "Q2")},
    )  # fmt: skip
    reponse, rows = read_run(run_dir)
    assert (reponse["reponses_mixtes"], reponse["reponses_a_tort"]) == (1, 1)
    assert [r["reponse_mixte"] for r in rows] == ["oui", "oui"]


def test_broken_json_outputs_share_one_reason_whatever_the_parser_says(tmp_path):
    run_dir, _ = run_answers(
        tmp_path, [("Q1", "LBC-01:1"), ("Q2", "LBC-01:1")],
        {q: [article("LBC-01:art-1")] for q in ("Q1", "Q2")},
        {"Q1": "{", "Q2": '{"abstention": false}'}, "--format", "json",
    )  # fmt: skip
    reponse, rows = read_run(run_dir)
    assert reponse["refus_par_motif"] == {"JSON invalide": 2}
    assert rows[0]["motif"] != rows[1]["motif"]  # le détail reste par question
