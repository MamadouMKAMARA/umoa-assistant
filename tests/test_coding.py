"""Tests du codage des échecs (`src/eval/coding.py`, ticket 23) : runs et jeu inventés."""
import csv
import json

import pytest

from src.eval import coding


def candidate(article):
    return {"unit_id": f"T:art-{article}", "texte_id": "T", "articles": [article]}


def make_run(tmp_path, answers):
    """`answers` : (id, attendus, articles donnés, articles cités, refus)."""
    run = tmp_path / "run"
    run.mkdir()
    questions = tmp_path / "questions.csv"
    lines = ["id,question,attendus,type_question,niveau,origine"]
    traces = []
    for qid, expected, given, cited, refused in answers:
        lines.append(f"{qid},q {qid},{expected},simple,2,main")
        traces.append({
            "id": qid,
            "stages": [{"name": "dense", "candidates": [candidate(a) for a in given]}],
            "sortie_llm": f"sortie {qid}",
            "refus": {"oui": refused, "motif": "abstention du LLM" if refused else None},
            "enveloppe": {"texte": "", "sources": [
                {"unit_id": f"T:art-{a}", "statut": "en vigueur"} for a in cited
            ]},
        })  # fmt: skip
    questions.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run / "traces.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in traces), encoding="utf-8"
    )
    return run, questions


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def search_run(tmp_path, found):
    """Un run de recherche : {id: trouves@10}."""
    run = tmp_path / "search"
    run.mkdir()
    lines = ["id,trouves@10"] + [f"{i},{f}" for i, f in found.items()]
    (run / "per_question.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def test_sheet_has_one_line_per_failure_named_after_the_first_losing_stage(tmp_path):
    run, questions = make_run(tmp_path, [
        ("Q1", "T:1", [1, 2], [1], False),  # réussite : pas de ligne
        ("Q2", "T:9", [1, 2], [1], False),  # hors des 10 premiers
        ("Q3", "T:7", [1, 2], [1], False),  # dans les 10, hors des passages donnés
        ("Q4", "T:2", [1, 2], [1], False),  # donné, mais non cité
        ("Q5", "T:1", [1, 2], [], True),  # donné, mais refus
        ("Q6", "", [1, 2], [], True),  # à refuser, refusée : pas un échec
    ])  # fmt: skip
    search = search_run(tmp_path, {"Q1": "T:1", "Q2": "", "Q3": "T:7", "Q4": "T:2", "Q5": "T:1", "Q6": ""})
    sheet = tmp_path / "sheet.csv"
    coding.main(["sheet", str(run), "--out", str(sheet), "--recherche", str(search),
                 "--questions", str(questions)])  # fmt: skip
    rows = read_csv(sheet)
    assert list(rows[0]) == [
        "id", "type_question", "niveau", "origine", "etape", "attendus_manquants", "sortie",
        "etiquette", "type_echec", "cause_parsing", "cause_renvoi",
    ]  # fmt: skip
    assert [(r["id"], r["etape"], r["attendus_manquants"]) for r in rows] == [
        ("Q2", "recherche", "T:9"), ("Q3", "coupe_top5", "T:7"), ("Q4", "reponse", "T:2"),
        ("Q5", "refus_a_tort", ""),
    ]  # fmt: skip
    assert rows[0]["sortie"] == "sortie Q2" and rows[0]["niveau"] == "2"
    assert all(r["type_echec"] == r["cause_parsing"] == r["etiquette"] == "" for r in rows)


def test_sheet_never_overwrites_an_existing_file(tmp_path):
    run, questions = make_run(tmp_path, [("Q1", "T:9", [1], [1], False)])
    sheet = tmp_path / "sheet.csv"
    sheet.write_text("codé à la main", encoding="utf-8")
    with pytest.raises(SystemExit, match="existe"):
        coding.main(["sheet", str(run), "--out", str(sheet), "--questions", str(questions)])
    assert sheet.read_text(encoding="utf-8") == "codé à la main"


def coded_sheet(tmp_path, rows, n_questions=90):
    """Une feuille codée : `rows` = (étape, type_echec, cause_parsing, cause_renvoi)."""
    sheet = tmp_path / "coded.csv"
    with open(sheet, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=coding.SHEET_COLUMNS, restval="")
        writer.writeheader()
        for i, (step, kind, parsing, cross) in enumerate(rows, start=1):
            writer.writerow({"id": f"Q{i}", "etape": step, "type_echec": kind,
                             "cause_parsing": parsing, "cause_renvoi": cross})  # fmt: skip
    (tmp_path / "coded.csv.meta.json").write_text(
        json.dumps({"n_questions": n_questions}), encoding="utf-8"
    )
    return sheet


def report(sheet, capsys):
    coding.main(["report", str(sheet)])
    return capsys.readouterr().out


def test_report_counts_failure_types_and_the_shares_of_parsing_and_cross_references(tmp_path, capsys):
    out = report(coded_sheet(tmp_path, [
        ("recherche", "trop bas", "non", "oui"),
        ("recherche", "trop bas", "non", "non"),
        ("recherche", "renvoi", "non", "oui"),
        ("reponse", "lecture", "oui", "non"),
    ]), capsys)  # fmt: skip
    assert "type d'échec | nombre | exemples | piste" in out
    assert "trop bas | 2 sur 4 | Q1, Q2 |" in out
    assert "parsing : 1 sur 4 (25 %) ; seuil 15 % (D-028) : atteint" in out
    assert "renvois : 2 sur 3 (67 %) des échecs de recherche ; seuil 1/3 (D-040) : atteint" in out
    assert "indicatif" not in out


def test_report_gives_a_range_when_lines_are_not_coded(tmp_path, capsys):
    out = report(coded_sheet(tmp_path, [
        ("recherche", "trop bas", "non", "non"),
        ("recherche", "", "", ""),
        ("reponse", "lecture", "non", "non"),
        ("reponse", "", "", ""),
    ]), capsys)  # fmt: skip
    assert "non codé | 2 sur 4 | Q2, Q4 |" in out
    assert "parsing : entre 0 et 2 sur 4 (0 % à 50 %) ; 2 non codées ; seuil 15 % (D-028) : indécis" in out
    assert "renvois : entre 0 et 1 sur 2 (0 % à 50 %) des échecs de recherche ; 1 non codée" in out


@pytest.mark.parametrize("n_questions", [89, None])
def test_report_says_it_decides_nothing_below_90_questions(tmp_path, capsys, n_questions):
    sheet = coded_sheet(tmp_path, [("recherche", "x", "non", "non")], n_questions)
    if n_questions is None:  # taille du run inconnue : on ne décide rien non plus
        (tmp_path / "coded.csv.meta.json").rename(tmp_path / "elsewhere.json")
    assert "indicatif, ne décide rien (D-052)" in report(sheet, capsys)


# Audit 12 : un faux signal (`pas_un_echec`) sort des dénominateurs de D-028 et D-040
def test_report_leaves_false_signals_out_of_both_denominators(tmp_path, capsys):
    real = [("recherche", "lecture", "oui", "oui")] + [("recherche", "lecture", "non", "non")] * 5
    false = [("recherche", "pas_un_echec", "", "")] * 3
    out = report(coded_sheet(tmp_path, real + false), capsys)
    assert "parsing : 1 sur 6 (17 %)" in out
    assert "renvois : 1 sur 6 (17 %)" in out
    assert "pas un échec : 3 sur 9 (hors dénominateurs)" in out
    assert "lecture | 6 sur 6 |" in out


# Audit 13 : le rapport rappelle que la feuille a été faite sans `--recherche`
@pytest.mark.parametrize("with_search", [True, False])
def test_report_recalls_the_warning_when_the_sheet_was_made_without_a_search_run(
    tmp_path, capsys, with_search
):
    run, questions = make_run(tmp_path, [("Q1", "T:9", [1], [1], False)])
    sheet = tmp_path / "sheet.csv"
    extra = ["--recherche", str(search_run(tmp_path, {"Q1": ""}))] if with_search else []
    coding.main(["sheet", str(run), "--out", str(sheet), "--questions", str(questions), *extra])
    capsys.readouterr()  # l'avertissement de `sheet` ne doit pas compter pour celui de `report`
    assert ("AVERTISSEMENT" in report(sheet, capsys).split("type d'échec")[0]) is not with_search


# Audit 14 : « je ne sais pas » caché dans une réponse gardée qui cite pourtant le bon article
def test_sheet_detects_a_hidden_i_do_not_know(tmp_path):
    run, questions = make_run(tmp_path, [("Q1", "T:1", [1], [1], False)])
    trace = json.loads((run / "traces.jsonl").read_text(encoding="utf-8"))
    trace["enveloppe"]["texte"] = "Je ne sais  pas [1]."
    (run / "traces.jsonl").write_text(json.dumps(trace) + "\n", encoding="utf-8")
    sheet = tmp_path / "sheet.csv"
    coding.main(["sheet", str(run), "--out", str(sheet), "--questions", str(questions)])
    assert [(r["id"], r["etape"]) for r in read_csv(sheet)] == [("Q1", "reponse")]


# Audit 7 (feuille codée réenregistrée par un tableur)
def test_report_reads_a_sheet_saved_with_a_bom_and_semicolons(tmp_path, capsys):
    sheet = coded_sheet(tmp_path, [("recherche", "lecture", "oui", "non")])
    rows = read_csv(sheet)
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=coding.SHEET_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    assert "parsing : 1 sur 1" in report(sheet, capsys)
