"""Assemblage des deux modules (phase 5, ticket 01) : modules factices, aucun modèle."""
import json
import shlex

import pytest

from src.router.ask import ask, main, texts_module
from tests.stats_base import build

MIXED = ("Combien de déposants de la microfinance au Mali en 2022, et quelle amende risque "
         "une banque qui ne déclare pas une opération suspecte ?")


@pytest.fixture
def base(tmp_path):
    return build(tmp_path)


def module(name, refused=None, asked=None):
    """Module factice : une phrase et sa source, ou un refus."""
    source = {"textes": {"article": "art. factice"}, "chiffres": {"tableau": 7}}[name]

    def call(question):
        if asked is not None:
            asked.append((name, question))
        envelope = {"trace_id": name, "module": name, "refus": {"oui": bool(refused), "motif": refused},
                    "texte": "" if refused else f"Phrase {name}.", "affirmations": [],
                    "sources": [] if refused else [source], "verification": {"avertissements": []}}
        shown = f"Refus : {refused}" if refused else f"Phrase {name}. Source {name}."
        return envelope, shown, {"trace_id": name}

    return call


def both(**refusals):
    return {name: module(name, refusals.get(name)) for name in ("textes", "chiffres")}


def test_mixed_envelope_keeps_each_part_with_its_own_sources(base):
    asked = []
    modules = {name: module(name, asked=asked) for name in ("textes", "chiffres")}
    trace = ask(MIXED, modules, base)
    envelope = trace["enveloppe"]
    assert envelope["module"] == "mixte" and not envelope["refus"]["oui"]
    assert [name for name, _ in asked] == ["chiffres", "textes"] and asked[0][1].endswith("en 2022")
    assert {part["module"]: part["sources"] for part in envelope["parties"]} == {
        "chiffres": [{"tableau": 7}], "textes": [{"article": "art. factice"}]}
    assert envelope["sources"] == [{"module": "chiffres", "tableau": 7}, {"module": "textes", "article": "art. factice"}]
    figures, texts = trace["affichage"].split("== Partie textes ==")
    assert "Source chiffres" in figures and "Source textes" not in figures and "Source textes" in texts
    assert trace["route"]["modules"] == "mixte" and trace["route"]["raisons"]


@pytest.mark.parametrize("refusals, total", [
    ({"chiffres": "donnée absente"}, False),
    ({"textes": "abstention du LLM"}, False),
    ({"textes": "abstention du LLM", "chiffres": "donnée absente"}, True),
])
def test_refusal_is_total_only_when_both_refuse_and_is_never_hidden(base, refusals, total):
    trace = ask(MIXED, both(**refusals), base)
    assert trace["enveloppe"]["refus"]["oui"] is total
    for name, reason in refusals.items():
        assert f"Refus : {reason}" in trace["affichage"]
        if total:
            assert f"{name} : {reason}" in trace["enveloppe"]["refus"]["motif"]


def test_single_module_answer_keeps_its_own_envelope(base):
    asked = []
    modules = {name: module(name, asked=asked) for name in ("textes", "chiffres")}
    trace = ask("Quelle amende risque une banque ?", modules, base)
    assert trace["enveloppe"]["module"] == "textes" and "parties" not in trace["enveloppe"]
    assert asked == [("textes", "Quelle amende risque une banque ?")]
    assert trace["affichage"] == "Phrase textes. Source textes."


def test_off_topic_question_is_refused_without_calling_a_module(base):
    trace = ask("Comment préparer un gâteau au chocolat ?", {}, base)
    assert trace["enveloppe"]["module"] == "aucun"
    assert trace["enveloppe"]["refus"] == {"oui": True, "motif": "hors périmètre"}
    assert "hors périmètre" in trace["affichage"]


@pytest.mark.parametrize("error", [ConnectionError("Ollama arrêté"), SystemExit("index absent")])
def test_unavailable_module_says_so_and_the_other_still_answers(base, error):
    def broken(question):
        raise error

    trace = ask(MIXED, {"textes": broken, "chiffres": module("chiffres")}, base)
    assert not trace["enveloppe"]["refus"]["oui"]
    assert "Source chiffres" in trace["affichage"]
    assert f"Refus : module indisponible\n{error}" in trace["affichage"]


CHUNK = {"chunk_id": "c1", "unit_id": "u1", "texte_id": "LBC-01", "articles": [5], "parties": [],
         "texte": "Extrait factice.", "citable": True, "score": 0.9}
INVENTORY = "id,statut,remplace_par\nLBC-01,en vigueur,\n"


def run_cli(question, base, tmp_path, capsys, **injected):
    options = {"search": lambda question, k: [CHUNK], "registry": {"LBC-01": {"statut": "en vigueur", "remplace_par": ""}},
               "embed": None, **injected}
    main([question, "--no-llm"], stats_dir=base, trace_path=tmp_path / "routeur.jsonl",
         figures_trace_path=tmp_path / "chiffres.jsonl", **options)
    return capsys.readouterr().out


def test_without_llm_figures_answer_and_texts_show_the_passages_found(base, tmp_path, capsys):
    out = run_cli(MIXED, base, tmp_path, capsys)
    assert "Source : BCEAO, base EDEN, tableau 7" in out
    assert "aucune réponse rédigée" in out and "[1] LBC-01, art. 5 (en vigueur) : Extrait factice." in out
    trace = json.loads((tmp_path / "routeur.jsonl").read_text(encoding="utf-8"))
    assert [part["module"] for part in trace["enveloppe"]["parties"]] == ["chiffres", "textes"]
    assert (tmp_path / "chiffres.jsonl").exists()  # pour `--choix` du module des chiffres


def test_unreachable_index_says_why_and_figures_still_answer(base, tmp_path, capsys):
    def search(question, k):
        raise ConnectionError("factice")

    out = run_cli(MIXED, base, tmp_path, capsys, search=search)
    assert "Ollama ne répond pas (factice)" in out and "Source : BCEAO" in out


def test_without_ollama_figures_answer_without_model_and_say_so(base, tmp_path, capsys):
    def no_server():
        raise ConnectionError("factice")

    main([MIXED], stats_dir=base, trace_path=tmp_path / "routeur.jsonl", figures_trace_path=tmp_path / "c.jsonl",
         search=lambda q, k: [CHUNK], registry={}, embed=None, list_models=no_server)
    out = capsys.readouterr().out
    assert "Chiffres sans modèle : Ollama ne répond pas" in out and "Source : BCEAO" in out
    assert "Refus : module indisponible" in out


def test_missing_statistics_base_does_not_silence_the_texts(tmp_path, capsys):
    out = run_cli("Quelle amende risque une banque ?", tmp_path / "absent", tmp_path, capsys)
    assert "Extrait factice." in out


def test_unisolated_figure_question_is_said_and_the_module_is_not_called(base):
    asked = []
    modules = {name: module(name, asked=asked) for name in ("textes", "chiffres")}
    trace = ask("Le PIB du Mali en 2022 et le délai de déclaration d'une opération suspecte ?", modules, base)
    assert [name for name, _ in asked] == ["textes"]
    assert "Je n'ai pas pu isoler la question chiffrée : posez-la seule" in trace["affichage"]


def test_each_part_shows_the_question_it_received_and_why(base):
    trace = ask(MIXED, both(), base)
    figures, texts = trace["affichage"].split("== Partie textes ==")
    assert "Question transmise : Combien de déposants de la microfinance au Mali en 2022\nPourquoi : chiffres" in figures
    assert "Question transmise : Quelle amende" in texts and "Pourquoi : textes" in texts


class Registry(dict):
    """Registre factice : l'empreinte sert à la trace du module des textes."""

    sha256 = "factice"


def texts_with(answer, passage):
    """Le vrai module des textes, avec une recherche et un modèle factices."""
    chunk = {**CHUNK, "texte": passage, "scores": {}, "ranks": {}}
    registry = Registry({"LBC-01": {"statut": "en vigueur", "remplace_par": ""}})
    return texts_module("factice", search=lambda q, k: [chunk], llm=lambda prompt: answer, registry=registry)


@pytest.mark.parametrize("answer, passage, absent", [
    ("Le montant factice est de 7 500 000 [1].", "Extrait factice.", "7 500 000"),
    ("Le montant factice est de 1 000 000 [1].", "Extrait factice : un million.", None),
    ("Le montant factice est d'un million [1].", "Extrait factice : 1.000.000.", None),
    ("Le montant factice est de 1.000.000, voir l'article 5 [1].", "Extrait factice : 1 000 000.", None),
    ("Le délai factice est de 10 jours [1].", "Extrait factice : dix (10) jours.", None),
])
def test_mixed_answer_flags_a_number_absent_from_the_cited_passage(base, monkeypatch, answer, passage, absent):
    monkeypatch.setattr("src.router.ask.llm_model_problem", lambda *args: None)
    trace = ask(MIXED, {"textes": texts_with(answer, passage), "chiffres": module("chiffres")}, base)
    assert not trace["enveloppe"]["refus"]["oui"]
    warning = "Ce nombre ne figure pas dans l'article cité"
    if absent:
        assert f"{warning} : {absent}" in trace["affichage"]
        assert any(absent in line for line in trace["enveloppe"]["verification"]["avertissements"])
    else:
        assert warning not in trace["affichage"]


UNREAD = "L'inflation galopante des ménages au Mali en 2023, c'est \"quoi\" ?"


def test_choice_command_keeps_the_no_llm_option_and_is_quoted_for_the_shell(base, tmp_path, capsys):
    out = run_cli(UNREAD, base, tmp_path, capsys)
    command = next(line for line in out.splitlines() if "src.stats.ask" in line)
    words = shlex.split(command.split("Relancez : ")[1].rstrip("."))
    assert words == ["python", "-m", "src.stats.ask", UNREAD, "--no-llm", "--choix", "N"]


def test_missing_statistics_base_is_reported_as_a_failure_not_off_topic(tmp_path, capsys):
    out = run_cli("Comment va l'inflation ?", tmp_path / "absent", tmp_path, capsys)
    assert "module indisponible" in out and "base des statistiques absente" in out
    assert "hors périmètre" not in out


def test_passages_below_the_refusal_threshold_are_a_refusal(base, tmp_path, capsys):
    out = run_cli("Quelle amende risque une banque ?", base, tmp_path, capsys,
                  search=lambda question, k: [{**CHUNK, "score": 0.1}])
    assert "Refus : aucune disposition pertinente" in out and "Extrait factice." not in out


def test_a_part_shows_only_its_own_reasons_and_a_shortened_single_question_is_shown(base):
    trace = ask("Combien de déposants au Mali en 2022, et combien de temps faut-il les garder ?", both(), base)
    figures, texts = trace["affichage"].split("== Partie textes ==")
    assert "la partie textes" not in figures and "la partie textes" in texts
    single = ask("Pour mon mémoire : quelle amende risque une banque ?", both(), base)
    assert single["affichage"].startswith("Question transmise : Quelle amende risque une banque ?\nPourquoi : textes")
