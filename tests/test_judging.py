"""Tests de l'outillage du juge (`src/eval/judging.py`, ticket 23) : runs inventés, LLM factice."""
import csv
import json

import pytest

from src.eval import judging


def make_run(tmp_path, answers, llm_model="small-model"):
    """Un run de réponse minuscule : `answers` est une liste de (id, type, affirmations | None)."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text(f"llm_model: {llm_model}\n", encoding="utf-8")
    rows, traces = ["id,type_question"], []
    for qid, kind, claims in answers:
        rows.append(f"{qid},{kind}")
        prompt = (
            "Consigne.\n\nPassages :\n\n[1] [T, art. 1, en vigueur]\nPassage un.\n\n"
            f"[2] [T, art. 2, en vigueur]\nPassage deux.\n\nQuestion : question {qid}"
        )
        candidates = [{"unit_id": "T:art-1"}, {"unit_id": "T:art-2"}]
        traces.append({
            "id": qid, "question": f"question {qid}", "prompt": prompt,
            "stages": [{"name": "dense", "candidates": candidates}],
            "refus": {"oui": claims is None, "motif": None},
            "enveloppe": {"affirmations": [
                {"texte": t, "citations": c} for t, c in claims or []
            ]},
        })  # fmt: skip
    (run / "per_question.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (run / "traces.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces), encoding="utf-8"
    )
    return run


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


ANSWERS = [
    ("Q1", "simple", [("Un.", ["T:art-1"]), ("Deux.", ["T:art-2"])]),
    ("Q2", "simple", [("Trois.", ["T:art-1"])]),
    ("Q3", "simple", [("Quatre.", ["T:art-1"])]),
    ("Q4", "version", [("Cinq.", ["T:art-2"])]),
    ("Q5", "refus", None),
]


def test_sample_draws_answered_questions_of_every_type_into_a_blind_sheet(tmp_path):
    run = make_run(tmp_path, ANSWERS)
    sheet = tmp_path / "sheet.csv"
    judging.main(["sample", str(run), "--out", str(sheet), "--n", "2"])
    rows = read_csv(sheet)
    assert list(rows[0]) == [
        "id", "type_question", "affirmation_no", "question", "affirmation", "passages",
        "verdict_humain",
    ]  # fmt: skip  # aucune colonne du juge
    assert {r["type_question"] for r in rows} == {"simple", "version"}
    assert len({r["id"] for r in rows}) == 2
    assert all(r["verdict_humain"] == "" for r in rows)
    cinq = next(r for r in rows if r["id"] == "Q4")
    assert cinq["passages"] == "[T:art-2] [T, art. 2, en vigueur]\nPassage deux."
    assert cinq["question"] == "question Q4"


class FakeLLM:
    model_name = "big-model:latest"
    model_version = "digest-1"

    def __init__(self, output="RAISONNEMENT : ok.\nVERDICT : APPUYÉE", fail_after=None):
        self.output, self.fail_after, self.calls = output, fail_after, 0

    def __call__(self, prompt):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        return self.output


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_judge_resumes_after_an_interruption_without_judging_an_answer_twice(tmp_path):
    run = make_run(tmp_path, ANSWERS)
    out = tmp_path / "judge.jsonl"
    args = ["judge", str(run), "--model", "big-model", "--out", str(out)]
    with pytest.raises(KeyboardInterrupt):
        judging.main(args, llm=FakeLLM(fail_after=3))  # Q1 (2 appels), Q2 (1), puis coupure
    assert [r["id"] for r in read_jsonl(out)] == ["Q1", "Q2"]
    resumed = FakeLLM()
    judging.main(args, llm=resumed)
    lines = read_jsonl(out)
    assert [r["id"] for r in lines] == ["Q1", "Q2", "Q3", "Q4"]  # le refus Q5 n'est pas jugé
    assert resumed.calls == 2
    assert lines[0]["grille"] == "juge-fidelite/1" and lines[0]["trace_sha"]
    assert [v["verdict"] for v in lines[0]["verdicts"]] == ["appuyée", "appuyée"]


def test_judge_again_when_the_trace_or_the_model_changed(tmp_path):
    run = make_run(tmp_path, [("Q1", "simple", [("Un.", ["T:art-1"])])])
    out = tmp_path / "judge.jsonl"
    args = ["judge", str(run), "--model", "big-model", "--out", str(out)]
    judging.main(args, llm=FakeLLM())
    traces = run / "traces.jsonl"
    traces.write_text(traces.read_text(encoding="utf-8").replace("Un.", "Autre."), encoding="utf-8")
    changed = FakeLLM()
    judging.main(args, llm=changed)
    other = FakeLLM()
    other.model_version = "digest-2"
    judging.main(args, llm=other)
    assert (changed.calls, other.calls) == (1, 1)
    assert len(read_jsonl(out)) == 3


@pytest.mark.parametrize("model", ["claude-sonnet", "Claude", "small-model", "small-model:latest"])
def test_judge_refuses_a_claude_model_and_the_answer_model(tmp_path, model):
    run = make_run(tmp_path, ANSWERS)
    out = tmp_path / "judge.jsonl"
    with pytest.raises(SystemExit, match="juge refusé"):
        judging.main(["judge", str(run), "--model", model, "--out", str(out)], llm=FakeLLM())
    assert not out.exists()


def make_decision_files(tmp_path, pairs):
    """Une feuille et des jugements : `pairs` liste (verdict humain, verdict du juge) par réponse."""
    sheet, out = tmp_path / "sheet.csv", tmp_path / "judge.jsonl"
    with open(sheet, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=judging.SHEET_COLUMNS)
        writer.writeheader()
        for i, (human, _) in enumerate(pairs):
            writer.writerow({"id": f"Q{i}", "affirmation_no": 1, "affirmation": "A.",
                             "verdict_humain": human})  # fmt: skip
    meta = {"run": "r", "traces": {f"Q{i}": "s" for i in range(len(pairs))},
            "lignes": [[f"Q{i}", 1] for i in range(len(pairs))]}  # fmt: skip
    (tmp_path / "sheet.csv.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with open(out, "w", encoding="utf-8") as f:
        for i, (_, judged) in enumerate(pairs):
            f.write(json.dumps({
                "run": "r", "id": f"Q{i}", "trace_sha": "s", "grille": "juge-fidelite/1",
                "modele": {"nom": "m", "version": "v"},
                "verdicts": [{"texte": "A.", "verdict": judged}],
            }) + "\n")  # fmt: skip
    return sheet, out


YES, NO = ("appuyée", "appuyée"), ("non appuyée", "non appuyée")


@pytest.mark.parametrize(
    "pairs, outcome",
    [
        ([YES] * 20 + [NO] * 10, "juge retenu"),
        ([YES] * 12 + [NO] * 12 + [("appuyée", "non appuyée"), ("non appuyée", "appuyée")] * 3,
         "juge retenu"),  # accord 0,80 et kappa 0,60 : les deux seuils exactement
        ([YES] * 18 + [NO] * 5 + [("appuyée", "non appuyée")] * 7, "juge écarté"),  # accord 0,77
        ([YES] * 27 + [("appuyée", "non appuyée")] * 3, "juge écarté"),  # accord 0,90, kappa 0
        ([YES] * 30, "juge écarté"),  # kappa non défini
        ([YES] * 19 + [NO] * 10, "essai, ne décide rien"),
    ],
)
def test_decide_applies_the_d030_rule(tmp_path, pairs, outcome):
    result = judging.decide(*make_decision_files(tmp_path, pairs))
    assert result["decision"] == outcome
    assert result["n"] == len(pairs)


def test_decide_counts_an_out_of_format_judge_as_disagreement(tmp_path):
    pairs = [("appuyée", "hors format"), ("non appuyée", "hors format"), ("APPUYEE", "appuyée"), NO]
    result = judging.decide(*make_decision_files(tmp_path, pairs))
    assert result["n"] == 4
    assert result["accord"] == pytest.approx(2 / 4)
    assert result["confusion"][("appuyée", "hors format")] == 1


# Audit 2 : tant qu'une case est vide, rien n'est calculé et aucun verdict du juge n'est montré
def test_decide_stops_while_a_human_verdict_is_empty_without_showing_the_judge(tmp_path, capsys):
    sheet, out = make_decision_files(tmp_path, [("", "appuyée"), YES, ("  ", "non appuyée")])
    with pytest.raises(SystemExit) as stop:
        judging.main(["decide", str(sheet), str(out)])
    assert stop.value.code == 2
    captured = capsys.readouterr()
    assert "Q0, Q2" in captured.err
    assert "appuyée" not in captured.out + captured.err


def test_decide_takes_an_answer_as_supported_only_if_every_claim_is(tmp_path):
    sheet, out = make_decision_files(tmp_path, [NO])
    with open(sheet, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=judging.SHEET_COLUMNS).writerow(
            {"id": "Q0", "affirmation_no": 2, "affirmation": "B.", "verdict_humain": "appuyée"}
        )
    line = json.loads(out.read_text(encoding="utf-8"))
    line["verdicts"] = [{"texte": "A.", "verdict": "appuyée"}, {"texte": "B.", "verdict": "non appuyée"}]
    out.write_text(json.dumps(line) + "\n", encoding="utf-8")
    result = judging.decide(sheet, out)
    assert (result["n"], result["accord"]) == (1, 1.0)
    assert result["confusion"] == {("non appuyée", "non appuyée"): 1}


def test_decide_counts_an_unjudged_answer_as_disagreement_and_prints_the_report(tmp_path, capsys):
    sheet, out = make_decision_files(tmp_path, [YES, NO])
    out.write_text(out.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    judging.main(["decide", str(sheet), str(out)])
    printed = capsys.readouterr().out
    assert "accord 1/2" in printed and "essai, ne décide rien" in printed and "κ" in printed


# Audit 1 : les affirmations sans citation (jamais soumises au juge) ne comptent pas dans l'accord
def test_a_judge_that_always_says_supported_is_never_retained_thanks_to_uncited_claims(tmp_path, capsys):
    pairs = [YES] * 24 + [("non appuyée", "appuyée")] * 6 + [("non appuyée", "sans citation")] * 30
    result = judging.decide(*make_decision_files(tmp_path, pairs))
    assert result["decision"] != "juge retenu"
    assert (result["n"], result["kappa"], result["sans_citation"]) == (30, 0, 30)
    assert "sans citation : 30" in judging.format_decision(result)


# Audit 3 : une ligne du tirage retirée de la feuille arrête le calcul
def test_decide_stops_when_drawn_lines_are_missing_from_the_sheet(tmp_path, capsys):
    run = make_run(tmp_path, ANSWERS)
    sheet, out = tmp_path / "sheet.csv", tmp_path / "judge.jsonl"
    judging.main(["sample", str(run), "--out", str(sheet)])
    judging.main(["judge", str(run), "--model", "big-model", "--out", str(out)], llm=FakeLLM())
    rows = read_csv(sheet)
    with open(sheet, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=judging.SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows({**r, "verdict_humain": "appuyée"} for r in rows if r["id"] != "Q2")
    with pytest.raises(SystemExit) as stop:
        judging.main(["decide", str(sheet), str(out)])
    assert stop.value.code == 2
    assert "Q2" in capsys.readouterr().err


# Audit 4 : les jugements d'un autre run dans le même fichier ne sont jamais mélangés
def test_judgements_of_several_runs_are_never_mixed(tmp_path, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    answers = [("Q1", "simple", [("Un.", ["T:art-1"])])]
    first, second = make_run(tmp_path / "a", answers), make_run(tmp_path / "b", answers)
    second = second.rename(second.parent / "other-run")
    sheet, out = tmp_path / "sheet.csv", tmp_path / "judge.jsonl"
    judging.main(["sample", str(first), "--out", str(sheet)])
    text = sheet.read_text(encoding="utf-8")
    sheet.write_text(text.rstrip("\n") + "appuyée\n", encoding="utf-8")
    judging.main(["judge", str(first), "--model", "big-model", "--out", str(out)], llm=FakeLLM())
    other = FakeLLM("RAISONNEMENT : non.\nVERDICT : NON APPUYÉE")
    judging.main(["judge", str(second), "--model", "big-model", "--out", str(out)], llm=other)
    assert other.calls == 1  # même trace, autre run : jugée à nouveau
    capsys.readouterr()
    result = judging.decide(sheet, out)
    assert result["confusion"] == {("appuyée", "appuyée"): 1}
    assert "1 jugement d'un autre run ou d'une autre trace ignoré" in capsys.readouterr().out


# Audit 5 : reprise après une ligne coupée au milieu d'un caractère ; U+2028 dans une affirmation
def test_judge_resumes_after_a_line_cut_in_the_middle_of_a_byte_and_keeps_u2028(tmp_path):
    run = make_run(tmp_path, [("Q1", "simple", [("Un\u2028deux é.", ["T:art-1"])]),
                              ("Q2", "simple", [("Trois.", ["T:art-1"])])])  # fmt: skip
    out = tmp_path / "judge.jsonl"
    args = ["judge", str(run), "--model", "big-model", "--out", str(out)]
    judging.main(args, llm=FakeLLM())
    first = out.read_bytes().split(b"\n")[0]
    out.write_bytes(first + b"\n" + '{"id": "Q2", "x": "é'.encode()[:-1])
    resumed = FakeLLM()
    judging.main(args, llm=resumed)
    assert resumed.calls == 1  # Q1 (avec U+2028) est reconnue, seule Q2 est rejugée
    assert [line["id"] for line in judging.read_judgements(out)] == ["Q1", "Q2"]


# Audit 6 : un juge de la famille du générateur, ou pas plus gros que le modèle jugé, est refusé
@pytest.mark.parametrize("model", [
    "Qwen2.5:14b", "qwen2.5:14b-instruct", "QWEN2.5:14B-instruct-q4_K_M", "qwen2.5:7b",
    "llama3.2:3b", "gemma3:12b", "anthropic/big:70b", "opus:70b", "my-Sonnet", "haiku:70b",
])  # fmt: skip
def test_judge_refuses_models_not_bigger_than_the_answer_model(tmp_path, model):
    run = make_run(tmp_path, ANSWERS, llm_model="qwen2.5:14b")
    with pytest.raises(SystemExit, match="juge refusé"):
        judging.check_judge_model(model, run)


@pytest.mark.parametrize("model", ["qwen2.5:32b", "gemma3:27b-it-q4_K_M", "mixtral:8x7b"])
def test_judge_accepts_a_bigger_model(tmp_path, model):
    run = make_run(tmp_path, ANSWERS, llm_model="qwen2.5:14b")
    judging.check_judge_model(model, run)


# Audit 7 : une feuille réenregistrée par un tableur (BOM, « ; ») se lit
@pytest.mark.parametrize("encoding, delimiter", [("utf-8-sig", ","), ("utf-8", ";"), ("utf-8-sig", ";")])
def test_decide_reads_a_sheet_saved_with_a_bom_or_semicolons(tmp_path, encoding, delimiter):
    sheet, out = make_decision_files(tmp_path, [YES, NO])
    rows = read_csv(sheet)
    with open(sheet, "w", encoding=encoding, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=judging.SHEET_COLUMNS, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)
    assert judging.decide(sheet, out)["accord"] == 1.0


# Audit 14 : les jugements se rapprochent de la feuille par id, pas par position
def test_decide_matches_judgements_to_the_sheet_by_id(tmp_path):
    sheet, out = make_decision_files(tmp_path, [YES, NO, NO])
    out.write_text("\n".join(reversed(out.read_text(encoding="utf-8").splitlines())) + "\n",
                   encoding="utf-8")  # fmt: skip
    assert judging.decide(sheet, out)["confusion"] == {
        ("appuyée", "appuyée"): 1, ("non appuyée", "non appuyée"): 2,
    }  # fmt: skip
