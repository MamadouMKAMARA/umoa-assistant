"""Tests de la réponse en ligne de commande (ticket 07)."""
import hashlib
from pathlib import Path

import pytest
from conftest import ENVELOPE_KEYS, ollama_has_qwen

from src.generation.answer import INSTRUCTION, answer, build_prompt, default_search, main, ollama_llm
from src.registry import load_registry

REGISTRY = load_registry(Path(__file__).resolve().parent.parent / "corpus" / "inventaire.csv")


def chunk(texte_id="LBC-01", articles=(5, 6), parties=("dispositif",), texte="texte factice",
          chunk_id="X-0001", unit_id=None, citable=True):
    """Un chunk sans statut ni `remplace_par` : ils se lisent dans le registre (D-016)."""
    return {
        "chunk_id": chunk_id, "unit_id": unit_id or chunk_id, "texte_id": texte_id,
        "articles": list(articles), "parties": list(parties), "texte": texte,
        "citable": citable, "score": 0.5,
    }  # fmt: skip




def five_chunks():
    """Cinq passages factices ; `unit_id` = U1…U5."""
    return [chunk(chunk_id=f"c{i}", unit_id=f"U{i}", texte=f"passage factice {i}") for i in range(1, 6)]


def ask(output, found=None, registry=REGISTRY):
    """Pose une question avec un LLM factice qui répond `output`."""
    found = five_chunks() if found is None else found
    return answer("Q", lambda q, k: found, lambda prompt: output, registry)


# 1. Consigne
def test_prompt_contains_instruction_on_sources_citation_idk_and_repealed_texts():
    prompt = build_prompt("Question ?", [chunk()], REGISTRY)
    assert "seulement à partir des passages" in prompt
    assert "numéro du passage" in prompt and "[1]" in prompt  # citer avec les marqueurs (ticket 09)
    assert "je ne sais pas" in prompt
    assert "abrogé" in prompt and "texte qui le remplace" in prompt


# 2. En-têtes, ordre et place de la question
def test_prompt_puts_each_chunk_after_its_own_header_in_rank_order_then_the_question():
    chunks = [
        chunk(texte_id="LBC-01", articles=(5, 6), texte="CORPS-0"),
        chunk(texte_id="LBC-02", articles=(9,), texte="CORPS-1"),
        chunk(texte_id="LBC-05", articles=(3, 4), texte="CORPS-2"),
        chunk(texte_id="LBC-04", articles=(12,), texte="CORPS-3"),
        chunk(texte_id="LBC-06", articles=(7, 8), texte="CORPS-4"),
    ]
    headers = [
        "[LBC-01, art. 5, 6, en vigueur]",
        "[LBC-02, art. 9, en vigueur]",
        "[LBC-05, art. 3, 4, abrogé, remplacé par LBC-03]",
        "[LBC-04, art. 12, en vigueur]",
        "[LBC-06, art. 7, 8, en vigueur]",
    ]
    prompt = build_prompt("MA-QUESTION", chunks, REGISTRY)
    blocks = [f"{header}\nCORPS-{i}" for i, header in enumerate(headers)]
    assert all(block in prompt for block in blocks)
    positions = [prompt.index(block) for block in blocks]
    assert positions == sorted(positions)
    assert prompt.index("MA-QUESTION") > positions[-1]


def test_prompt_numbers_the_passages_from_1_in_rank_order():
    prompt = build_prompt("Q", [chunk(texte="CORPS-A"), chunk(texte="CORPS-B")], REGISTRY)
    assert "[1] [LBC-01, art. 5, 6, en vigueur]\nCORPS-A" in prompt
    assert "[2] [LBC-01, art. 5, 6, en vigueur]\nCORPS-B" in prompt


# 3. Texte abrogé
def test_header_of_a_repealed_text_names_its_replacement():
    prompt = build_prompt("Q", [chunk(texte_id="LBC-05")], REGISTRY)
    assert "[LBC-05, art. 5, 6, abrogé, remplacé par LBC-03]" in prompt


# 4. Chunk sans article
def test_header_of_a_chunk_without_article_lists_its_parts_instead():
    prompt = build_prompt("Q", [chunk(articles=(), parties=("préambule",))], REGISTRY)
    assert "[LBC-01, préambule, en vigueur]" in prompt
    assert "art." not in prompt.split("Passages")[1]


# 5. Chaîne recherche -> prompt -> LLM
def test_answer_searches_with_k_then_sends_the_built_prompt_to_the_llm():
    calls, prompts = [], []
    found = [chunk(texte="CORPS")]

    def search(question, k):
        calls.append((question, k))
        return found

    answer("MA-QUESTION", search, llm=lambda prompt: prompts.append(prompt) or "", registry=REGISTRY, k=5)
    assert calls == [("MA-QUESTION", 5)]
    assert prompts == [build_prompt("MA-QUESTION", found, REGISTRY)]


# 6. Ligne de commande (point 12 : texte, puis sources numérotées, puis avertissements)
@pytest.fixture(autouse=True)
def cli_trace_file(tmp_path, monkeypatch):
    """Les appels de `main` écrivent leur trace dans un fichier temporaire, jamais dans `traces/`."""
    from src.generation import answer as module

    path = tmp_path / "traces" / "cli.jsonl"
    monkeypatch.setattr(module, "TRACE_PATH", path)
    return path


def test_cli_prints_the_text_then_numbered_sources_then_warnings_after_searching_5_chunks(capsys):
    found = [
        chunk(chunk_id="LBC-01-0007", unit_id="U1", articles=(5,), texte="Extrait factice un."),
        chunk(chunk_id="LBC-05-0003", unit_id="U2", texte_id="LBC-05", articles=(9,), texte="Extrait deux."),
    ]
    calls = []

    def search(question, k):
        calls.append((question, k))
        return found

    main(["MA-QUESTION"], search=search, llm=lambda prompt: "Phrase A [1]. Phrase B [2][7].")
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert calls == [("MA-QUESTION", 5)]
    assert "[1] LBC-01, art. 5 (en vigueur) : Extrait factice un." in lines
    assert "[2] LBC-05, art. 9 (abrogé, remplacé par LBC-03) : Extrait deux." in lines
    assert out.index("Phrase A [1]") < out.index("Sources") < out.index("[1] LBC-01") < out.index("Avertissements")
    assert "- citation [7] invalide : hors contexte" in lines


def test_cli_prints_a_refusal_with_its_motive_and_no_sources(capsys):
    main(["Q"], search=lambda q, k: [chunk()], llm=lambda prompt: "Je ne sais pas.")
    out = capsys.readouterr().out
    assert "Refus : abstention du LLM" in out.splitlines()
    assert "Sources" not in out


def test_cli_without_question_exits_with_a_usage_message(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([], search=lambda q, k: [], llm=lambda prompt: "")
    assert exit_info.value.code != 0
    assert "usage" in capsys.readouterr().err.lower()


# 7. Intégration avec le vrai qwen2.5:3b (`ollama_has_qwen` : tests/conftest.py)
@pytest.mark.ollama
@pytest.mark.skipif(not ollama_has_qwen(), reason="Ollama ou qwen2.5:3b absent")
def test_real_qwen_returns_a_non_empty_answer_from_fake_passages():
    found = [
        chunk(texte="Passage factice A.", chunk_id="a"),
        chunk(texte="Passage factice B.", chunk_id="b"),
    ]
    envelope = answer("Que dit le passage A ?", lambda q, k: found, ollama_llm(), registry=REGISTRY, k=5)
    assert set(envelope) == ENVELOPE_KEYS
    assert envelope["refus"]["oui"] or envelope["affirmations"]


# Audit : options du LLM réel (température 0 ; contexte élargi, les prompts font ~1 500 à 1 900 tokens)
def test_ollama_llm_sends_temperature_0_and_a_8192_token_context(monkeypatch):
    sent = {}

    def fake_generate(**kwargs):
        sent.update(kwargs)
        return {"response": "REPONSE"}

    import ollama

    monkeypatch.setattr(ollama, "generate", fake_generate)
    assert ollama_llm("m")("PROMPT") == "REPONSE"
    assert sent["model"] == "m" and sent["prompt"] == "PROMPT"
    assert sent["options"] == {"temperature": 0, "num_ctx": 8192}


# Audit (ticket 01) : la ligne de commande réutilise le registre déjà chargé pour contrôler l'index
def test_cli_gives_the_loaded_registry_ids_to_the_default_search(tmp_path, monkeypatch):
    from src.generation import answer as module

    inventory = tmp_path / "inventaire.csv"
    inventory.write_text("id,statut,remplace_par\nT-2,en vigueur,\nT-1,en vigueur,\n", encoding="utf-8")
    given = {}

    def fake_default_search(**kwargs):
        given.update(kwargs)
        return lambda question, k: []

    monkeypatch.setattr(module, "default_search", fake_default_search)
    main(["Q"], llm=lambda prompt: "", inventory=inventory)
    assert given["text_ids"] == ["T-1", "T-2"]


# Audit : index absent -> message clair, sortie non nulle
def test_cli_with_a_missing_index_tells_how_to_build_it(monkeypatch):
    from src.generation import answer as module

    def missing(*args, **kwargs):
        raise FileNotFoundError("meta.json")

    monkeypatch.setattr(module, "load_index", missing)
    with pytest.raises(SystemExit) as exit_info:
        main(["Q"], llm=lambda prompt: "")
    assert "python -m src.retrieval.index build" in str(exit_info.value)


# Audit : fraîcheur de l'index (même contrôle que `run.py --dense`)
@pytest.fixture
def tiny_index(tmp_path):
    import json

    import numpy as np

    from src.retrieval.index import build_index

    corpus = tmp_path / "corpus"
    (corpus / "T-01").mkdir(parents=True)
    pages = corpus / "T-01" / "pages.jsonl"
    pages.write_text(json.dumps({"page": 1, "text": "factice"}) + "\n", encoding="utf-8")
    import hashlib

    sha = {"T-01": hashlib.sha256(pages.read_bytes()).hexdigest()}
    embed = lambda texts: np.ones((len(texts), 2))  # noqa: E731
    index = build_index([chunk(chunk_id="c1")], embed, "fake", {}, digest="dig1", corpus_sha=sha)
    index.save(tmp_path / "idx")
    return tmp_path, embed, pages


def fresh_search(tmp_path, embed, digest="dig1"):
    return default_search(
        index_dir=tmp_path / "idx", embed=embed, digest=lambda model: digest,
        corpus_dir=tmp_path / "corpus", text_ids=["T-01"], model="fake",
    )  # fmt: skip


def test_default_search_returns_the_index_search_when_everything_is_fresh(tiny_index):
    tmp_path, embed, _ = tiny_index
    assert fresh_search(tmp_path, embed)("q", 1)[0]["chunk_id"] == "c1"


def test_default_search_refuses_a_corpus_that_changed_since_the_build(tiny_index):
    tmp_path, embed, pages = tiny_index
    pages.write_text("modifié\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="index périmé.*T-01"):
        fresh_search(tmp_path, embed)


def test_default_search_refuses_a_different_installed_model_digest(tiny_index):
    tmp_path, embed, _ = tiny_index
    with pytest.raises(SystemExit, match="digest"):
        fresh_search(tmp_path, embed, digest="autre")


# Ticket 01 de la phase 2 (D-016) : un inventaire incohérent est refusé au démarrage
def test_cli_refuses_an_incoherent_inventory_before_any_search(tmp_path):
    bad = tmp_path / "inventaire.csv"
    bad.write_text("id,statut,remplace_par\nT-1,abrogee,\n", encoding="utf-8")

    def search(question, k):
        raise AssertionError("la recherche ne doit pas être appelée")

    with pytest.raises(SystemExit) as exit_info:
        main(["Q"], search=search, llm=lambda prompt: "", inventory=bad)
    assert "ligne 2" in str(exit_info.value) and "statut" in str(exit_info.value)


# 7 (ticket 01 de la phase 2, D-016). L'en-tête lit le registre, pas le chunk
def test_header_follows_an_injected_registry_without_touching_the_chunk(tmp_path):
    inventory = tmp_path / "inventaire.csv"
    inventory.write_text(
        "id,statut,remplace_par\nLBC-03,en vigueur,\nLBC-04,abrogé,LBC-03\n", encoding="utf-8"
    )
    registry = load_registry(inventory)
    # Chunk d'un ancien index (7 novembre) : statut périmé recopié, que l'en-tête doit ignorer.
    found = {**chunk(texte_id="LBC-04", articles=(12,)), "statut": "en vigueur", "remplace_par": ""}
    assert "[LBC-04, art. 12, en vigueur]" in build_prompt("Q", [found], REGISTRY)
    assert "[LBC-04, art. 12, abrogé, remplacé par LBC-03]" in build_prompt("Q", [found], registry)


def test_header_of_a_text_missing_from_the_registry_raises_a_clear_error():
    with pytest.raises(KeyError, match="LBC-99"):
        build_prompt("Q", [chunk(texte_id="LBC-99")], REGISTRY)


# Ticket 09, point 1 : l'enveloppe de D-017
def test_envelope_has_exactly_the_agreed_keys():
    envelope = ask("Phrase A [1].")
    assert set(envelope) == {
        "trace_id", "module", "refus", "texte", "affirmations", "sources", "verification",
    }
    assert envelope["module"] == "textes"
    assert envelope["refus"] == {"oui": False, "motif": None}


# Point 2 : un identifiant de trace par appel
def test_two_calls_give_two_different_trace_ids():
    assert ask("Phrase A [1].")["trace_id"] != ask("Phrase A [1].")["trace_id"]


# Point 3 : une affirmation = une phrase, avec ses marqueurs
def test_each_sentence_becomes_an_affirmation_with_the_unit_ids_of_its_markers():
    envelope = ask("Phrase A [1]. Phrase B [2][3].")
    assert envelope["affirmations"] == [
        {"texte": "Phrase A.", "citations": ["U1"]},
        {"texte": "Phrase B.", "citations": ["U2", "U3"]},
    ]
    assert envelope["texte"] == "Phrase A [1]. Phrase B [2][3]."


# Point 4 : une citation valide donne une source complète
def test_a_valid_citation_gives_a_source_with_registry_status_and_excerpt():
    found = [chunk(unit_id="LBC-01:art-5", texte_id="LBC-01", articles=(5,), texte="Texte factice de l'article.")]
    envelope = ask("Phrase A [1].", found)
    assert envelope["sources"] == [
        {
            "unit_id": "LBC-01:art-5", "texte_id": "LBC-01", "article": "art. 5",
            "statut": "en vigueur", "remplace_par": None, "extrait": "Texte factice de l'article.",
        }
    ]
    assert envelope["verification"] == {
        "citations_invalides": [], "affirmations_sans_citation": [], "avertissements": [],
    }


def test_excerpt_is_cut_at_the_end_of_a_word_within_300_characters():
    long_text = "mot " * 100  # 400 caractères
    envelope = ask("Phrase A [1].", [chunk(texte=long_text)])
    excerpt = envelope["sources"][0]["extrait"]
    assert excerpt == ("mot " * 75).rstrip() + "…"  # 299 caractères + « … »
    cut_mid_word = ask("Phrase A [1].", [chunk(texte="abcdefghi " * 40)])["sources"][0]["extrait"]
    assert cut_mid_word.endswith("abcdefghi…") and len(cut_mid_word) <= 301


# Point 5 : numéro hors plage
def test_a_marker_beyond_the_passages_is_invalid_out_of_context():
    envelope = ask("Phrase A [1]. Phrase B [9].")
    assert envelope["verification"]["citations_invalides"] == [
        {"marqueur": 9, "unit_id": None, "motif": "hors contexte"}
    ]
    assert envelope["affirmations"][1]["citations"] == []


# Point 6 : préambule non citable
def test_a_chunk_without_a_citable_field_is_invalid_non_citable():
    bare = {k: v for k, v in chunk(unit_id="U1").items() if k != "citable"}
    envelope = ask("Phrase A [1].", [bare])
    assert envelope["refus"]["motif"] == "citations invalides"
    assert envelope["verification"]["citations_invalides"][0]["motif"] == "non citable"


def test_a_marker_on_a_non_citable_chunk_is_invalid_non_citable():
    found = [
        chunk(unit_id="LBC-01:preambule", articles=(), parties=("préambule",), citable=False),
        chunk(unit_id="U2"),
    ]
    envelope = ask("Phrase A [1]. Phrase B [2].", found)
    assert envelope["verification"]["citations_invalides"] == [
        {"marqueur": 1, "unit_id": "LBC-01:preambule", "motif": "non citable"}
    ]
    assert envelope["affirmations"][0]["citations"] == []


# Point 7 : valide + invalide
def test_a_mix_of_valid_and_invalid_citations_keeps_the_answer_with_a_warning():
    envelope = ask("Phrase A [1]. Phrase B [9].")
    assert envelope["refus"] == {"oui": False, "motif": None}
    assert [s["unit_id"] for s in envelope["sources"]] == ["U1"]
    assert envelope["verification"]["avertissements"] == [
        "citation [9] invalide : hors contexte",
        "affirmation sans citation : « Phrase B. »",  # tous ses marqueurs sont invalides (7b)
    ]


# Point 8 : aucune citation valide
def test_no_valid_citation_means_a_refusal_with_motive_invalid_citations():
    envelope = ask("Phrase A [9].")
    assert envelope["refus"] == {"oui": True, "motif": "citations invalides"}
    assert envelope["affirmations"] == [] and envelope["sources"] == []
    assert envelope["texte"] == ""


# Point 9 : abstention du LLM (C2 : la formule ET aucune citation valide)
@pytest.mark.parametrize("output", ["Je ne sais pas.", "JE  NE\u00a0SAIS PAS [9]."])
def test_the_idk_formula_without_any_valid_citation_is_a_refusal_with_empty_affirmations_and_sources(output):
    envelope = ask(output)
    assert envelope["refus"] == {"oui": True, "motif": "abstention du LLM"}
    assert envelope["affirmations"] == [] and envelope["sources"] == []


def test_a_hesitation_next_to_a_valid_citation_keeps_the_answer():
    envelope = ask("Je ne sais pas tout, mais la règle existe [1].")
    assert envelope["refus"] == {"oui": False, "motif": None}
    assert [s["unit_id"] for s in envelope["sources"]] == ["U1"]


# Point 10 : citer une disposition abrogée reste valide
def test_citing_a_repealed_text_stays_valid_and_shows_status_and_replacement():
    envelope = ask("Phrase A [1].", [chunk(texte_id="LBC-05", unit_id="LBC-05:art-3", articles=(3,))])
    assert envelope["refus"]["oui"] is False
    source = envelope["sources"][0]
    assert (source["texte_id"], source["statut"], source["remplace_par"]) == ("LBC-05", "abrogé", "LBC-03")
    assert envelope["verification"]["citations_invalides"] == []


# Point 11 : le statut suit le registre injecté, pas le chunk
def test_the_source_status_follows_the_injected_registry(tmp_path):
    inventory = tmp_path / "inventaire.csv"
    inventory.write_text(
        "id,statut,remplace_par\nLBC-03,en vigueur,\nLBC-04,abrogé,LBC-03\n", encoding="utf-8"
    )
    found = [{**chunk(texte_id="LBC-04"), "statut": "en vigueur", "remplace_par": ""}]
    assert ask("Phrase A [1].", found)["sources"][0]["statut"] == "en vigueur"
    source = ask("Phrase A [1].", found, load_registry(inventory))["sources"][0]
    assert (source["statut"], source["remplace_par"]) == ("abrogé", "LBC-03")


# Point 13 : une ligne de trace par appel
def test_cli_appends_one_version_2_trace_line_per_call(cli_trace_file):
    import json

    found = [chunk(unit_id="U1", articles=(5,))]
    main(["MA-QUESTION"], search=lambda q, k: found, llm=lambda prompt: "Phrase A [1].")
    main(["MA-QUESTION"], search=lambda q, k: found, llm=lambda prompt: "Je ne sais pas.")
    first, second = [json.loads(line) for line in cli_trace_file.read_text(encoding="utf-8").splitlines()]
    assert first["schema_version"] == 2 and first["question"] == "MA-QUESTION"
    assert first["trace_id"] == first["enveloppe"]["trace_id"] != second["trace_id"]
    assert first["prompt"].endswith("Question : MA-QUESTION") and "[1] [LBC-01, art. 5" in first["prompt"]
    assert first["sortie_llm"] == "Phrase A [1]."
    assert first["refus"] == {"oui": False, "motif": None}
    assert first["verification"] == first["enveloppe"]["verification"]
    assert first["retour"] is None
    assert second["refus"]["motif"] == "abstention du LLM"
    stage = first["stages"][0]
    assert stage["candidates"][0]["unit_id"] == "U1" and stage["candidates"][0]["ranks"] == {"dense": 1}
    assert first["versions"]["inventory_sha"] == REGISTRY.sha256


# B2 : la ligne de commande charge l'index de la référence `nettoyage`
def test_default_search_loads_the_nettoyage_reference_index_by_default(monkeypatch):
    from src.generation import answer as module

    seen = {}

    def fake_load(directory, embed, model):
        seen["directory"] = Path(directory)
        raise FileNotFoundError("stop")

    monkeypatch.setattr(module, "load_index", fake_load)
    with pytest.raises(FileNotFoundError):
        default_search(embed=lambda t: None, text_ids=[])
    assert seen["directory"].name == "bge-m3-dispositions-nettoyage"


def test_default_search_refuses_an_index_built_with_other_cleaning_rules(tmp_path):
    import hashlib
    import json

    import numpy as np

    from src.retrieval.index import build_index

    corpus = tmp_path / "corpus" / "T-01"
    corpus.mkdir(parents=True)
    pages = corpus / "pages.jsonl"
    pages.write_text(json.dumps({"page": 1, "text": "factice"}) + "\n", encoding="utf-8")
    sha = {"T-01": hashlib.sha256(pages.read_bytes()).hexdigest()}
    embed = lambda texts: np.ones((len(texts), 2))  # noqa: E731
    chunking = {"strategy": "dispositions", "cleaning": ["page_numbers"], "cleaning_sha": "autre"}
    build_index([chunk(chunk_id="c1")], embed, "fake", chunking, digest="d", corpus_sha=sha).save(tmp_path / "idx")
    with pytest.raises(SystemExit, match="nettoyage"):
        default_search(
            index_dir=tmp_path / "idx", embed=embed, digest=lambda m: "d",
            corpus_dir=tmp_path / "corpus", text_ids=["T-01"], model="fake",
        )  # fmt: skip


# C1 : formes de marqueurs et découpage
@pytest.mark.parametrize("marker", ["[1, 2]", "[ 1 , 2 ]"])
def test_a_marker_with_several_numbers_or_spaces_cites_each_passage(marker):
    envelope = ask(f"Phrase A {marker}.")
    assert envelope["affirmations"] == [{"texte": "Phrase A.", "citations": ["U1", "U2"]}]


def test_markers_after_the_full_stop_belong_to_the_sentence_before_it():
    envelope = ask("Phrase A. [1] Phrase B. [2]")
    assert envelope["affirmations"] == [
        {"texte": "Phrase A.", "citations": ["U1"]},
        {"texte": "Phrase B.", "citations": ["U2"]},
    ]


def test_a_fragment_made_only_of_markers_attaches_to_the_previous_sentence():
    for output in ("Phrase A.\n[1]\nPhrase B [2].", "Phrase A\n[1]\nPhrase B [2]."):
        envelope = ask(output)
        assert [a["citations"] for a in envelope["affirmations"]] == [["U1"], ["U2"]]


def test_a_capital_letter_after_a_full_stop_without_space_starts_a_new_sentence():
    envelope = ask("Phrase A [1].Phrase B [2].")
    assert [a["texte"] for a in envelope["affirmations"]] == ["Phrase A.", "Phrase B."]


# N4 : doublons
def test_repeated_citations_and_identical_warnings_appear_once():
    envelope = ask("Phrase A [1][1]. Phrase B [9]. Phrase C [1][9].")
    assert envelope["affirmations"][0]["citations"] == ["U1"]
    assert envelope["verification"]["avertissements"] == [
        "citation [9] invalide : hors contexte",  # une seule fois malgré deux marqueurs [9]
        "affirmation sans citation : « Phrase B. »",  # Phrase C a une citation valide
    ]


# N5 : extrait
def test_excerpt_drops_leading_blanks_backs_off_on_any_blank_and_cuts_a_blankless_text():
    def excerpt(text):
        return ask("Phrase A [1].", [chunk(texte=text)])["sources"][0]["extrait"]

    assert excerpt("  \n  Début.") == "Début."
    assert excerpt("mot\t" * 100) == ("mot " * 75).rstrip() + "…"  # la tabulation devient une espace (15)
    assert excerpt("x" * 400) == "x" * 300 + "…"


# C3 : versions et étapes de la trace CLI (mêmes clés que la trace d'évaluation)
def test_cli_trace_has_the_evaluation_version_keys_plus_the_llm_model(cli_trace_file):
    import json

    from src.trace import VERSION_KEYS

    llm = lambda prompt: "Phrase A [1]."  # noqa: E731
    llm.model_name = "modele-factice"
    main(["Q"], search=lambda q, k: [chunk()], llm=llm)
    versions = json.loads(cli_trace_file.read_text(encoding="utf-8"))["versions"]
    assert set(versions) == set(VERSION_KEYS) | {"llm_model"}
    assert versions["llm_model"] == "modele-factice"
    assert versions["prompt_sha"] == hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest()
    assert len(versions["config_sha"]) == 64
    assert versions["index_sha"] is None and versions["embedding_model"] is None  # recherche injectée


def test_cli_trace_has_a_duration_in_ms_for_the_search_stage_and_the_generation_stage(cli_trace_file):
    import json

    main(["Q"], search=lambda q, k: [chunk()], llm=lambda prompt: "Phrase A [1].")
    stages = json.loads(cli_trace_file.read_text(encoding="utf-8"))["stages"]
    assert [s["name"] for s in stages] == ["dense", "generation"]
    assert all(isinstance(s["duration_ms"], float) and s["duration_ms"] >= 0 for s in stages)


def test_ollama_llm_exposes_its_model_name():
    assert ollama_llm("m").model_name == "m"


def test_index_versions_are_read_from_the_index_meta_and_none_without_it(tiny_index):
    from src.generation.answer import index_versions

    tmp_path, _, _ = tiny_index
    found = index_versions(tmp_path / "idx")
    assert found["embedding_model"] == "fake" and found["embedding_digest"] == "dig1"
    assert len(found["index_sha"]) == 64
    assert index_versions(tmp_path / "absent") == {
        "index_sha": None, "embedding_model": None, "embedding_digest": None,
    }


def test_versions_fall_back_to_none_outside_a_git_repository(tmp_path):
    from src.generation.answer import _versions

    versions = _versions(REGISTRY, root=tmp_path)
    assert versions["git_commit"] is None and versions["git_dirty"] is None
    assert versions["inventory_sha"] == REGISTRY.sha256


# Corrections après essai réel (8a) : une sortie sans phrase est « réponse vide », pas une abstention
@pytest.mark.parametrize("output", ["", "  \n\t "])
def test_a_blank_output_is_a_refusal_with_motive_empty_answer(output):
    envelope = ask(output)
    assert envelope["refus"] == {"oui": True, "motif": "réponse vide"}
    assert envelope["texte"] == "" and envelope["affirmations"] == [] and envelope["sources"] == []


# 8b : des phrases mais aucun marqueur
def test_sentences_without_any_marker_are_refused_with_a_no_citation_warning():
    envelope = ask("Phrase sans marqueur. Autre phrase.")
    assert envelope["refus"] == {"oui": True, "motif": "oubli de citer"}
    assert "aucune citation" in envelope["verification"]["avertissements"]


# 8c : tous les marqueurs invalides (comportement conservé)
def test_only_invalid_markers_are_refused_with_the_invalid_citation_warnings():
    envelope = ask("Phrase A [9]. Phrase B [8].")
    assert envelope["refus"] == {"oui": True, "motif": "citations invalides"}
    assert envelope["verification"]["avertissements"] == [
        "citation [9] invalide : hors contexte", "citation [8] invalide : hors contexte",
    ]


# 7b : affirmation sans citation valide dans une réponse gardée
def test_a_kept_answer_warns_about_each_sentence_without_a_valid_citation():
    envelope = ask("Phrase A [1]. Phrase B. Phrase C [9].")
    assert envelope["refus"] == {"oui": False, "motif": None}
    assert envelope["verification"]["affirmations_sans_citation"] == ["Phrase B.", "Phrase C."]
    assert envelope["verification"]["avertissements"] == [
        "citation [9] invalide : hors contexte",
        "affirmation sans citation : « Phrase B. »",
        "affirmation sans citation : « Phrase C. »",
    ]


def test_the_warning_cuts_a_long_unsourced_sentence_at_60_characters_at_a_word_end():
    sentence = "Une phrase " + "longue " * 20 + "sans citation."
    envelope = ask(f"Phrase A [1]. {sentence}")
    assert envelope["verification"]["affirmations_sans_citation"] == [sentence]
    assert envelope["verification"]["avertissements"] == [
        "affirmation sans citation : « " + "Une phrase " + "longue " * 6 + "longue… »"
    ]


def test_the_unsourced_sentences_list_is_empty_by_default_and_in_refusals():
    assert ask("Phrase A [1].")["verification"]["affirmations_sans_citation"] == []
    assert ask("Phrase A [9].")["verification"]["affirmations_sans_citation"] == []
    assert ask("")["verification"]["affirmations_sans_citation"] == []


# 15 : l'extrait tient sur une ligne
def test_excerpt_collapses_any_run_of_blanks_into_one_space_before_cutting():
    def excerpt(text):
        return ask("Phrase A [1].", [chunk(texte=text)])["sources"][0]["extrait"]

    assert excerpt("Ligne un.\n\nLigne\t deux.  \n fin") == "Ligne un. Ligne deux. fin"
    # Les 300 caractères se comptent après la réduction des blancs.
    assert excerpt("a\n\n\n\n" * 200) == ("a " * 150).rstrip() + "…"


# 16 : non-régression, sortie réelle de qwen2.5:3b sur Q002 rejouée sans LLM
Q002_OUTPUT = (
    "[1] Je ne sais pas, le passage [4] est abrogé et remplacé par [LBC-03], donc il ne peut pas être "
    "utilisé pour répondre à cette question. Cependant, je peux vous dire que selon l'article 8 de "
    "[LBC-02], les institutions financières doivent déclarer à la CENTIF les transactions en espèces "
    "d'un montant égal ou supérieur à 15 millions de francs CFA. Comme 20 millions de francs CFA est "
    "supérieur à ce seuil, la banque devrait déclarer cette opération à la CENTIF. "
)


def test_the_real_q002_output_is_kept_and_warns_about_the_uncited_sentence_starting_with_cependant():
    found = five_chunks()
    found[3] = chunk(texte_id="LBC-05", chunk_id="c4", unit_id="U4", texte="passage factice 4")
    envelope = ask(Q002_OUTPUT, found)
    assert envelope["refus"] == {"oui": False, "motif": None}
    assert [s["unit_id"] for s in envelope["sources"]] == ["U1", "U4"]
    assert envelope["sources"][1]["remplace_par"] == "LBC-03"
    warnings = envelope["verification"]["avertissements"]
    assert any(w.startswith("affirmation sans citation : « Cependant") for w in warnings)
    assert len(envelope["verification"]["affirmations_sans_citation"]) == 2  # « Cependant… » et « Comme… »


def test_the_refusal_for_an_empty_answer_is_displayed_as_a_refusal_with_its_motive(capsys):
    main(["Q"], search=lambda q, k: five_chunks(), llm=lambda prompt: "[1]")
    assert "Refus : oubli de citer" in capsys.readouterr().out.splitlines()


# Ticket 10, point 1 : refus par seuil avant la génération
def scored(score, **scores):
    """Un passage factice dont le dernier score vaut `score` (sans `scores` : champ `score`)."""
    found = chunk(unit_id="U1")
    found["score"] = score
    if scores:
        found["scores"] = scores
    return found


class CountingLlm:
    """LLM factice qui compte ses appels."""

    def __init__(self, output="Phrase A [1]."):
        self.calls = 0
        self.output = output

    def __call__(self, prompt):
        self.calls += 1
        return self.output


def ask_with_threshold(found, threshold, llm=None):
    llm = llm or CountingLlm()
    envelope = answer("Q", lambda q, k: found, llm, REGISTRY, threshold=threshold)
    return envelope, llm


def test_a_best_score_strictly_below_the_threshold_is_refused_without_calling_the_llm():
    envelope, llm = ask_with_threshold([scored(0.40), scored(0.30)], threshold=0.5)
    assert envelope["refus"] == {"oui": True, "motif": "aucune disposition pertinente"}
    assert envelope["texte"] == "" and envelope["affirmations"] == [] and envelope["sources"] == []
    assert envelope["verification"]["seuil"] == {"meilleur_score": 0.40, "seuil": 0.5}
    assert envelope["verification"]["avertissements"] == []  # clés existantes intactes
    assert llm.calls == 0


# Point 2 : score égal au seuil ou au-dessus -> comportement inchangé
@pytest.mark.parametrize("score", [0.5, 0.9])
def test_a_best_score_equal_to_or_above_the_threshold_gives_the_normal_answer(score):
    envelope, llm = ask_with_threshold([scored(score)], threshold=0.5)
    assert envelope["refus"] == {"oui": False, "motif": None}
    assert [s["unit_id"] for s in envelope["sources"]] == ["U1"]
    assert "seuil" not in envelope["verification"]
    assert llm.calls == 1


def test_without_a_threshold_a_very_low_score_is_not_refused():
    envelope, llm = ask_with_threshold([scored(-5.0)], threshold=None)
    assert envelope["refus"]["oui"] is False and llm.calls == 1


# Point 3 : le score lu est celui de la dernière étape
def test_the_rerank_score_decides_not_the_dense_score():
    high_dense_low_rerank = scored(0.9, dense=0.9, rerank=-3.0)  # `score` reste celui de dense
    envelope, llm = ask_with_threshold([high_dense_low_rerank], threshold=0.0)
    assert envelope["refus"]["motif"] == "aucune disposition pertinente"
    assert envelope["verification"]["seuil"]["meilleur_score"] == -3.0
    assert llm.calls == 0
    low_dense_high_rerank = scored(0.1, dense=0.1, rerank=2.0)
    assert ask_with_threshold([low_dense_high_rerank], threshold=0.0)[0]["refus"]["oui"] is False


def test_the_fused_score_decides_over_the_single_retriever_scores():
    fused = scored(12.0, dense=0.9, bm25=12.0, fused=0.016)
    envelope, _ = ask_with_threshold([fused], threshold=0.02)
    assert envelope["verification"]["seuil"]["meilleur_score"] == 0.016


# Point 4 : aucun candidat
def test_no_candidate_is_refused_without_calling_the_llm():
    envelope, llm = ask_with_threshold([], threshold=0.5)
    assert envelope["refus"] == {"oui": True, "motif": "aucune disposition pertinente"}
    assert envelope["verification"]["seuil"] == {"meilleur_score": None, "seuil": 0.5}
    assert llm.calls == 0


# Point 6 : la ligne de commande utilise la constante REFUSAL_THRESHOLD, et son empreinte en dépend
def test_cli_refuses_below_the_module_threshold_and_the_threshold_changes_the_config_sha(
    cli_trace_file, monkeypatch, capsys
):
    import json

    from src.generation import answer as module

    llm = CountingLlm()
    shas = []
    for threshold in (None, 0.5):
        monkeypatch.setattr(module, "REFUSAL_THRESHOLD", threshold)
        main(["Q"], search=lambda q, k: [scored(0.3)], llm=llm)
        shas.append(json.loads(cli_trace_file.read_text(encoding="utf-8").splitlines()[-1]))
    assert shas[0]["refus"]["oui"] is False and llm.calls == 1
    assert shas[1]["refus"]["motif"] == "aucune disposition pertinente"
    assert shas[1]["verification"]["seuil"] == {"meilleur_score": 0.3, "seuil": 0.5}
    assert shas[0]["versions"]["config_sha"] != shas[1]["versions"]["config_sha"]
    assert "Refus : aucune disposition pertinente" in capsys.readouterr().out.splitlines()


# Audit ticket 10, constat 1 : les marqueurs se comptent sur la sortie brute
@pytest.mark.parametrize(
    "output, expected",
    [("[1]", (1, 1)), ("[1][2]", (2, 2)), ("[2]\nA [1].", (2, 2)), ("[1, 9]", (2, 1)), ("", (0, 0))],
)
def test_count_markers_counts_every_marker_of_the_raw_output(output, expected):
    from src.generation.answer import count_markers

    assert count_markers(output, five_chunks()) == expected


def test_count_markers_judges_a_non_citable_passage_invalid():
    from src.generation.answer import count_markers

    found = [chunk(unit_id="U1", citable=False), chunk(unit_id="U2")]
    assert count_markers("[2]\nA [1].", found) == (2, 1)


# Audit, mineur : un score NaN ne fausse ni le meilleur score ni le refus
def test_best_score_ignores_nan_and_is_none_when_every_score_is_nan():
    from src.generation.answer import best_score

    nan = float("nan")
    assert best_score([scored(nan), scored(0.4), scored(nan)]) == 0.4
    assert best_score([scored(0.4), scored(nan)]) == 0.4  # même si NaN vient après
    assert best_score([scored(nan)]) is None


def test_candidates_with_only_nan_scores_are_refused_without_calling_the_llm():
    envelope, llm = ask_with_threshold([scored(float("nan"))], threshold=0.5)
    assert envelope["refus"]["motif"] == "aucune disposition pertinente" and llm.calls == 0


# Audit, mineur : `score` d'un vrai Pipeline avec reranker vaut le score de la dernière étape
def test_a_real_pipeline_with_a_fake_reranker_is_refused_on_the_rerank_score():
    from src.retrieval.pipeline import Pipeline

    class FakeReranker:
        name = "fake"
        truncated = 0

        def rerank(self, question, texts):
            return [-3.0] * len(texts)

    def dense(question, k):
        return [{**chunk(chunk_id=f"c{i}"), "score": 0.9} for i in range(1, 4)]

    pipeline = Pipeline({"dense": dense}, k=2, reranker=FakeReranker(), rerank_depth=3)
    llm = CountingLlm()
    envelope = answer("Q", pipeline, llm, REGISTRY, threshold=0.0)
    assert envelope["verification"]["seuil"] == {"meilleur_score": -3.0, "seuil": 0.0}
    assert llm.calls == 0


# Audit, mineur : un refus par seuil n'appelle pas le LLM, donc ni prompt, ni sortie, ni étape generation
def test_cli_threshold_refusal_has_no_prompt_no_output_and_no_generation_stage(
    cli_trace_file, monkeypatch
):
    import json

    from src.generation import answer as module

    monkeypatch.setattr(module, "REFUSAL_THRESHOLD", 0.5)
    main(["Q"], search=lambda q, k: [scored(0.3)], llm=CountingLlm())
    trace = json.loads(cli_trace_file.read_text(encoding="utf-8"))
    assert trace["prompt"] is None and trace["sortie_llm"] is None
    assert [s["name"] for s in trace["stages"]] == ["dense"]


# Ticket 08, point 1 : le format de sortie ne change pas l'enveloppe
CANONICAL = "Phrase A [1]. Phrase B [2][3]."
JSON_OUTPUT = (
    '{"abstention": false, "affirmations": ['
    '{"texte": "Phrase A.", "passages": [1]}, {"texte": "Phrase B.", "passages": [2, 3]}]}'
)


def ask_in(output_format, output):
    found = five_chunks()
    return answer("Q", lambda q, k: found, lambda prompt: output, REGISTRY, output_format=output_format)


def without_trace_id(envelope):
    return {key: value for key, value in envelope.items() if key != "trace_id"}


@pytest.mark.parametrize("output_format", ["json", "json-contraint"])
def test_the_same_answer_in_markers_and_in_json_gives_the_same_envelope(output_format):
    expected = ask_in("marqueurs", CANONICAL)
    assert expected["refus"]["oui"] is False
    assert without_trace_id(ask_in(output_format, JSON_OUTPUT)) == without_trace_id(expected)


# Point 2 : un JSON invalide est un refus au motif explicite, jamais une réponse
@pytest.mark.parametrize(
    "output",
    [
        '{"abstention": false, "affirmations": [{"texte": "Phrase A.", "passa',  # tronqué
        '{"abstention": false}',  # clé « affirmations » manquante
        '{"abstention": false, "affirmations": [{"texte": "Phrase A."}]}',  # clé « passages » manquante
        '{"abstention": false, "affirmations": [{"texte": "Phrase A.", "passages": "1"}]}',  # mauvais type
        '{"abstention": false, "affirmations": [{"texte": "Phrase A.", "passages": [9]}]}',  # hors liste
        '["Phrase A. [1]"]',  # pas un objet
    ],
)
@pytest.mark.parametrize("output_format", ["json", "json-contraint"])
def test_an_invalid_json_output_is_refused_with_an_explicit_motive_never_answered(output_format, output):
    envelope = ask_in(output_format, output)
    assert envelope["refus"]["oui"] is True
    assert envelope["refus"]["motif"].startswith("JSON invalide : ")
    assert envelope["texte"] == "" and envelope["affirmations"] == [] and envelope["sources"] == []


# Point 3 : « oubli de citer » (rien à citer ou aucun marqueur), distinct de l'abstention
@pytest.mark.parametrize(
    "output", ["[1]", "[1][2]", " [1] [2] ", "Phrase sans marqueur.", "Phrase A. Phrase B."]
)
def test_markers_alone_or_text_without_any_marker_is_refused_as_forgot_to_cite(output):
    envelope = ask(output)
    assert envelope["refus"] == {"oui": True, "motif": "oubli de citer"}
    assert envelope["texte"] == "" and envelope["affirmations"] == [] and envelope["sources"] == []


@pytest.mark.parametrize("output_format", ["json", "json-contraint"])
def test_a_json_answer_without_any_passage_number_is_refused_as_forgot_to_cite(output_format):
    output = '{"abstention": false, "affirmations": [{"texte": "Phrase A.", "passages": []}]}'
    assert ask_in(output_format, output)["refus"] == {"oui": True, "motif": "oubli de citer"}


# Point 4 : l'abstention garde son motif, en marqueurs comme en JSON
@pytest.mark.parametrize("output_format", ["json", "json-contraint"])
@pytest.mark.parametrize(
    "output",
    [
        '{"abstention": true, "affirmations": []}',
        '{"abstention": false, "affirmations": [{"texte": "Je ne sais pas.", "passages": []}]}',
    ],
)
def test_a_json_abstention_keeps_the_motive_abstention_du_llm(output_format, output):
    envelope = ask_in(output_format, output)
    assert envelope["refus"] == {"oui": True, "motif": "abstention du LLM"}
    assert envelope["affirmations"] == [] and envelope["sources"] == []


def test_the_idk_formula_alone_is_an_abstention_not_a_forgotten_citation():
    assert ask("Je ne sais pas.")["refus"]["motif"] == "abstention du LLM"


# Point 5 : en mode contraint, le schéma est passé au moteur (champ `format` d'Ollama)
def fake_ollama(sent):
    from types import SimpleNamespace

    def generate(**kwargs):
        sent.update(kwargs)
        return {"response": "REPONSE"}

    return SimpleNamespace(generate=generate)


def test_the_constrained_json_mode_passes_the_answer_schema_to_the_engine_in_the_format_field():
    from src.generation.answer import ANSWER_SCHEMA

    sent = {}
    assert ollama_llm("m", output_format="json-contraint", client=fake_ollama(sent))("PROMPT") == "REPONSE"
    assert sent["format"] == ANSWER_SCHEMA
    assert sent["model"] == "m" and sent["options"] == {"temperature": 0, "num_ctx": 8192}
    assert set(ANSWER_SCHEMA["required"]) == {"abstention", "affirmations"}


@pytest.mark.parametrize("output_format", ["marqueurs", "json"])
def test_the_other_modes_send_no_format_field_to_the_engine(output_format):
    sent = {}
    ollama_llm("m", output_format=output_format, client=fake_ollama(sent))("PROMPT")
    assert "format" not in sent


# Point 6 : le format est une option de configuration, visible dans les empreintes de la trace
def read_cli_trace(path):
    import json

    return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])


def test_the_default_format_keeps_the_instruction_and_the_config_fingerprint_of_existing_runs(cli_trace_file):
    import json

    main(["Q"], search=lambda q, k: [chunk()], llm=lambda prompt: "Phrase A [1].")
    versions = read_cli_trace(cli_trace_file)["versions"]
    assert versions["prompt_sha"] == hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest()
    old_config = {  # la configuration d'avant le ticket 08 : sans clé `output_format`
        "k": 5, "pipeline": {"retrievers": ["dense"], "fusion": "none", "reranker": "none"},
        "index": "bge-m3-dispositions-nettoyage", "llm_model": None, "refusal_threshold": 0.5,
    }  # fmt: skip
    expected = hashlib.sha256(json.dumps(old_config, sort_keys=True).encode("utf-8")).hexdigest()
    assert versions["config_sha"] == expected


def test_the_json_format_uses_its_own_instruction_and_changes_both_fingerprints(cli_trace_file):
    from src.generation.answer import INSTRUCTION_JSON

    main(["Q"], search=lambda q, k: [chunk()], llm=lambda prompt: "Phrase A [1].")
    default = read_cli_trace(cli_trace_file)
    main(
        ["Q", "--format", "json"], search=lambda q, k: [chunk()],
        llm=lambda prompt: '{"abstention": false, "affirmations": [{"texte": "Phrase A.", "passages": [1]}]}',
    )  # fmt: skip
    trace = read_cli_trace(cli_trace_file)
    assert trace["prompt"].startswith(INSTRUCTION_JSON) and "abstention" in INSTRUCTION_JSON
    assert trace["versions"]["prompt_sha"] == hashlib.sha256(INSTRUCTION_JSON.encode("utf-8")).hexdigest()
    assert trace["versions"]["config_sha"] != default["versions"]["config_sha"]
    assert trace["refus"]["oui"] is False and trace["enveloppe"]["texte"] == "Phrase A [1]."


def test_count_markers_in_json_counts_every_passage_number_and_zero_for_an_invalid_json():
    from src.generation.answer import count_markers

    output = (
        '{"abstention": false, "affirmations": [{"texte": "A.", "passages": [1, 2]},'
        ' {"texte": "B.", "passages": [9]}]}'
    )
    assert count_markers(output, five_chunks(), "json") == (3, 2)
    assert count_markers('{"abstention": fal', five_chunks(), "json-contraint") == (0, 0)


# Audit : affirmation JSON sans texte, clôture markdown, marqueurs dans le texte, abstention prioritaire
def json_answer(*items, abstention=False):
    import json

    return json.dumps(
        {"abstention": abstention, "affirmations": [{"texte": t, "passages": p} for t, p in items]}
    )


@pytest.mark.parametrize("output_format", ["json", "json-contraint"])
@pytest.mark.parametrize("empty", ["", "   ", "[2]", " . "])
def test_a_json_affirmation_without_any_word_joins_its_passages_to_the_previous_one(output_format, empty):
    envelope = ask_in(output_format, json_answer(("Phrase A.", [1]), (empty, [3])))
    assert envelope["texte"] == "Phrase A [1][3]."
    assert [a["citations"] for a in envelope["affirmations"]] == [["U1", "U3"]]


@pytest.mark.parametrize("output_format", ["json", "json-contraint"])
def test_json_affirmations_all_without_text_are_refused_as_forgot_to_cite(output_format):
    envelope = ask_in(output_format, json_answer(("", [1]), ("  ", [2])))
    assert envelope["refus"] == {"oui": True, "motif": "oubli de citer"}


def test_the_answer_schema_requires_a_non_empty_text():
    from src.generation.answer import ANSWER_SCHEMA

    assert ANSWER_SCHEMA["properties"]["affirmations"]["items"]["properties"]["texte"]["minLength"] == 1


@pytest.mark.parametrize("fence", ["```json\n{}\n```", "```\n{}\n```", "  ```json\n{}```\n"])
def test_one_markdown_fence_around_the_json_object_is_tolerated(fence):
    output = json_answer(("Phrase A.", [1]))
    envelope = ask_in("json", fence.replace("{}", output))
    assert envelope["texte"] == "Phrase A [1]."


@pytest.mark.parametrize(
    "wrapped", ["Voici : {}", "{} Fin.", "```json\n{}\n```\n```json\n{}\n```", "```python\n{}\n```"]
)
def test_any_other_text_around_the_json_object_stays_an_invalid_json(wrapped):
    output = json_answer(("Phrase A.", [1]))
    envelope = ask_in("json", wrapped.replace("{}", output))
    assert envelope["refus"]["motif"].startswith("JSON invalide : ")


def test_json_text_is_stripped_and_its_own_markers_are_removed_and_not_counted():
    from src.generation.answer import count_markers

    output = json_answer(("  Phrase A [2]. ", [1]))
    envelope = ask_in("json", output)
    assert envelope["texte"] == "Phrase A [1]."
    assert envelope["affirmations"][0]["texte"] == "Phrase A."
    assert count_markers(output, five_chunks(), "json") == (1, 1)


def test_a_json_abstention_wins_even_with_affirmations():
    envelope = ask_in("json", json_answer(("Phrase A.", [1]), abstention=True))
    assert envelope["refus"] == {"oui": True, "motif": "abstention du LLM"}


# Ticket 07 : le modèle de réponse est un paramètre `--model`
@pytest.fixture
def ollama_calls(monkeypatch):
    """Remplace `ollama.generate` : note le modèle demandé, rend une phrase factice (aucun serveur)."""
    import ollama

    asked = []

    def generate(model, prompt, options=None, **extra):
        asked.append(model)
        return {"response": "Phrase A [1]."}

    monkeypatch.setattr(ollama, "generate", generate)
    return asked


def test_the_model_option_is_the_one_asked_of_ollama_and_named_in_the_trace(cli_trace_file, ollama_calls):
    main(
        ["Q", "--model", "modele-factice:7b"], search=lambda q, k: [chunk()],
        list_models=lambda: ["modele-factice:7b"],
    )
    assert ollama_calls == ["modele-factice:7b"]
    assert read_cli_trace(cli_trace_file)["versions"]["llm_model"] == "modele-factice:7b"


def test_two_models_give_two_config_fingerprints_and_the_same_model_gives_the_same_one(
    cli_trace_file, ollama_calls
):
    def config_sha_of(model):
        main(["Q", "--model", model], search=lambda q, k: [chunk()], list_models=lambda: [model])
        return read_cli_trace(cli_trace_file)["versions"]["config_sha"]

    assert config_sha_of("modele-a:1b") != config_sha_of("modele-b:7b")
    assert config_sha_of("modele-a") == config_sha_of("modele-a:latest")  # deux écritures d'un même modèle


def test_a_model_named_without_a_tag_is_the_latest_one_everywhere(cli_trace_file, ollama_calls):
    main(["Q", "--model", "modele-a"], search=lambda q, k: [chunk()], list_models=lambda: ["modele-a:latest"])
    assert ollama_calls == ["modele-a:latest"]
    assert read_cli_trace(cli_trace_file)["versions"]["llm_model"] == "modele-a:latest"


def test_without_the_model_option_the_default_model_is_qwen_and_the_old_fingerprint_is_kept(
    cli_trace_file, ollama_calls
):
    main(["Q"], search=lambda q, k: [chunk()], list_models=lambda: ["qwen2.5:3b"])
    versions = read_cli_trace(cli_trace_file)["versions"]
    assert ollama_calls == ["qwen2.5:3b"] and versions["llm_model"] == "qwen2.5:3b"
    # Empreinte écrite dans les traces de experiments/reponse (run du 2026-12-18).
    assert versions["config_sha"] == "1632ee1c266e82cc80cc57b3116511e444aa757e7bad9801ba4bcdeaa5d8903e"


def test_a_model_absent_from_ollama_exits_with_code_2_and_the_pull_command_on_stderr(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["Q", "--model", "modele-absent:9b"], search=lambda q, k: [chunk()], list_models=lambda: ["autre:1b"])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "ollama pull modele-absent:9b" in err and "Traceback" not in err


def test_an_ollama_server_that_does_not_answer_exits_with_code_2_and_says_to_serve(capsys):
    def down():
        raise ConnectionError("refusée")

    with pytest.raises(SystemExit) as exit_info:
        main(["Q"], search=lambda q, k: [chunk()], list_models=down)
    assert exit_info.value.code == 2
    assert "ollama serve" in capsys.readouterr().err
