"""Tests du juge de fidélité (`src/eval/judge.py`, ticket 14) : LLM factice, jamais d'Ollama."""
import pytest

from src.eval.judge import agreement, judge_envelope

PASSAGES = {"U1": "Texte du passage un.", "U2": "Texte du passage deux."}


def envelope(*affirmations, refus=None):
    """Une enveloppe minimale : seules les affirmations comptent pour le juge."""
    return {
        "refus": {"oui": refus is not None, "motif": refus},
        "affirmations": [{"texte": t, "citations": c} for t, c in affirmations],
    }


def fixed_llm(output):
    return lambda prompt: output


# Point 1 : verdicts lus par affirmation, raisonnement et sortie brute conservés
def test_judge_reads_one_verdict_per_claim_and_keeps_reasoning_and_raw_output():
    outputs = iter([
        "RAISONNEMENT : le passage le dit.\nVERDICT : APPUYÉE",
        "RAISONNEMENT : absent du passage.\nVERDICT : NON APPUYÉE",
    ])
    result = judge_envelope(
        "Q ?", envelope(("A.", ["U1"]), ("B.", ["U2"])), PASSAGES, lambda prompt: next(outputs)
    )
    first, second = result["verdicts"]
    assert (first["verdict"], second["verdict"]) == ("appuyée", "non appuyée")
    assert first["texte"] == "A." and first["citations"] == ["U1"]
    assert first["raisonnement"] == "le passage le dit."
    assert first["brut"] == "RAISONNEMENT : le passage le dit.\nVERDICT : APPUYÉE"


# Point 2 : sortie hors format signalée, comptée à part, jamais « appuyée »
@pytest.mark.parametrize(
    "output",
    [
        "RAISONNEMENT : ok.",  # pas de ligne VERDICT
        "RAISONNEMENT : ok.\nVERDICT : PEUT-ÊTRE",  # autre mot
        "",
        "Je pense que c'est appuyée.",  # verdict hors de la ligne VERDICT
        "VERDICT : APPUYÉE ET NON APPUYÉE",
    ],
)
def test_out_of_format_output_is_flagged_counted_apart_and_never_supported(output):
    result = judge_envelope("Q ?", envelope(("A.", ["U1"])), PASSAGES, fixed_llm(output))
    assert result["verdicts"][0]["verdict"] == "hors format"
    assert result["verdicts"][0]["brut"] == output
    assert result["comptes"] == {"appuyée": 0, "non appuyée": 0, "hors format": 1, "sans citation": 0}


def test_verdict_line_tolerates_case_and_accents_and_repeated_agreeing_lines():
    output = "VERDICT : non APPUYEE\nRAISONNEMENT : r.\nverdict : Non appuyée"
    result = judge_envelope("Q ?", envelope(("A.", ["U1"])), PASSAGES, fixed_llm(output))
    assert result["verdicts"][0]["verdict"] == "non appuyée"
    assert result["verdicts"][0]["raisonnement"] == "r."


# Point 3 : température 0 ; modèle, version du modèle et version de la grille consignés
def test_ollama_judge_llm_sends_temperature_0_and_exposes_model_name_and_version(monkeypatch):
    import ollama

    from src.eval import judge

    sent = {}

    def fake_generate(**kwargs):
        sent.update(kwargs)
        return {"response": "SORTIE"}

    monkeypatch.setattr(ollama, "generate", fake_generate)
    monkeypatch.setattr(judge, "embedding_digest", lambda model: f"digest-de-{model}")
    llm = judge.ollama_judge_llm("m")
    assert llm("PROMPT") == "SORTIE"
    assert sent["model"] == "m" and sent["prompt"] == "PROMPT"
    assert sent["options"]["temperature"] == 0
    assert (llm.model_name, llm.model_version) == ("m", "digest-de-m")


def test_result_records_grid_version_model_name_and_model_version():
    from src.eval.judge import GRID_VERSION

    llm = fixed_llm("VERDICT : APPUYÉE")
    llm.model_name, llm.model_version = "m", "abc123"
    result = judge_envelope("Q ?", envelope(("A.", ["U1"])), PASSAGES, llm)
    assert GRID_VERSION == "juge-fidelite/1"
    assert result["grille"] == "juge-fidelite/1"
    assert result["modele"] == {"nom": "m", "version": "abc123"}


# Point 4 : accord brut et kappa de Cohen sur un cas calculé à la main
def test_agreement_and_cohen_kappa_match_a_hand_computed_case():
    # A = appuyée, N = non appuyée.        1 2 3 4 5 6 7 8 9 10
    human = ["A", "A", "A", "A", "A", "A", "N", "N", "N", "N"]
    judge = ["A", "A", "A", "A", "N", "N", "A", "N", "N", "N"]
    # Accord : positions 1-4 (4) et 8-10 (3) = 7 sur 10 = 0,7.
    # Marges : humain A 6/10, N 4/10 ; juge A 5/10, N 5/10.
    # Accord par hasard p_e = 0,6 * 0,5 + 0,4 * 0,5 = 0,5.
    # kappa = (0,7 - 0,5) / (1 - 0,5) = 0,4.
    result = agreement(human, judge)
    assert result["n"] == 10
    assert result["accord"] == pytest.approx(0.7)
    assert result["kappa"] == pytest.approx(0.4)
    assert result["motif"] is None


# Point 5 : un juge qui dit toujours « appuyée » sur un jeu déséquilibré
def test_always_supported_judge_on_unbalanced_set_has_high_agreement_but_zero_kappa():
    human = ["A"] * 9 + ["N"]
    judge = ["A"] * 10
    # Accord 9/10 = 0,9 ; p_e = 0,9 * 1 + 0,1 * 0 = 0,9 ; kappa = 0 / 0,1 = 0.
    result = agreement(human, judge)
    assert result["accord"] == pytest.approx(0.9)
    assert result["kappa"] == pytest.approx(0.0)


# Point 6 : entrées invalides et kappa non défini
@pytest.mark.parametrize("a, b", [(["A", "N"], ["A"]), ([], []), (["A"], [])])
def test_agreement_of_lists_of_different_lengths_or_empty_is_a_value_error(a, b):
    with pytest.raises(ValueError):
        agreement(a, b)


def test_kappa_is_undefined_with_a_reason_when_both_sides_have_one_identical_class():
    result = agreement(["A", "A", "A"], ["A", "A", "A"])
    assert result["kappa"] is None
    assert result["accord"] == 1.0 and result["n"] == 3
    assert result["motif"]


# --- Corrections après audit ---


def test_contradictory_verdict_lines_are_out_of_format_never_supported():
    from src.eval.judge import parse_output

    out = "RAISONNEMENT : r.\nVERDICT : NON APPUYÉE\nVERDICT : APPUYÉE"
    assert parse_output(out)[0] == "hors format"


@pytest.mark.parametrize(
    "line, expected",
    [
        ("VERDICT: APPUYÉE.", "appuyée"),
        ("**VERDICT** : APPUYÉE", "appuyée"),
        ("VERDICT : **NON APPUYÉE**", "non appuyée"),
        ("VERDICT : NON APPUYÉE", "non appuyée"),
        ("VERDICT : NON  APPUYÉE.", "non appuyée"),
        ("- VERDICT : NON APPUYÉE", "non appuyée"),
    ],
)
def test_common_markdown_and_punctuation_variants_are_read(line, expected):
    from src.eval.judge import parse_output

    assert parse_output(f"RAISONNEMENT : r.\n{line}")[0] == expected


def test_result_records_judge_options_with_temperature_0():
    from src.eval.judge import JUDGE_OPTIONS, judge_envelope

    env = {"affirmations": []}
    result = judge_envelope("q", env, {}, lambda p: "")
    assert result["options"] == JUDGE_OPTIONS
    assert JUDGE_OPTIONS["temperature"] == 0


def test_claim_without_citation_is_not_sent_to_judge_and_counted_apart():
    from src.eval.judge import judge_envelope

    calls = []
    env = {"affirmations": [{"texte": "a", "citations": []}]}
    result = judge_envelope("q", env, {}, lambda p: calls.append(p) or "VERDICT : APPUYÉE")
    assert calls == []
    assert result["verdicts"][0]["verdict"] == "sans citation"
    assert result["comptes"]["sans citation"] == 1 and result["comptes"]["appuyée"] == 0


def test_refusal_envelope_gives_no_verdict():
    from src.eval.judge import judge_envelope

    result = judge_envelope("q", {"affirmations": []}, {}, lambda p: "")
    assert result["verdicts"] == [] and sum(result["comptes"].values()) == 0


def test_missing_cited_passage_raises_naming_the_unit():
    from src.eval.judge import judge_envelope

    env = {"affirmations": [{"texte": "a", "citations": ["LBC-01:art-3"]}]}
    with pytest.raises(KeyError, match="LBC-01:art-3"):
        judge_envelope("q", env, {}, lambda p: "")
