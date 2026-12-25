"""Tests du rejugement (`src/eval/rejudge.py`, ticket 23) : runs inventés, rien n'est lancé."""
import json
import subprocess

import pytest

from src.eval import rejudge


def test_plan_prints_the_three_runs_of_d039_without_launching_anything(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("aucune commande ne doit être lancée")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    rejudge.main(["--plan"])
    commands = [line.strip() for line in capsys.readouterr().out.splitlines()
                if line.strip().startswith("python -m src.eval.run")]  # fmt: skip
    assert all("--dense" in c and "--hypothesis" in c for c in commands)
    assert all("--index-dir indexes/bge-m3-dispositions-nettoyage" in c for c in commands)
    # Audit 8 : étape 1, puis les étapes 2 et 3 avec et sans le filtre selon son résultat
    assert [("--citable-only" in c, "--rerank" in c, "--hybrid" in c) for c in commands] == [
        (True, False, False), (True, True, False), (False, True, False),
        (True, False, True), (False, False, True),
    ]  # fmt: skip


def make_run(tmp_path, name, hits, n=90, at5=None, options=(), extra=(), version=()):
    """Un run de recherche de `n` questions : rang 1 si trouvée (`hits`), rien sinon."""
    run = tmp_path / name
    run.mkdir()
    lines = ["id,type_question,attendus,recall@5,recall@10,first_hit_rank", *extra]
    for i in range(n):
        found = i in hits
        short = found if at5 is None else i in at5
        kind = "version" if i in version else "simple"
        lines.append(f"Q{i},{kind},T:1,{float(short)},{float(found)},{1 if found else ''}")
    (run / "per_question.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = {
        "pipeline": {
            "retrievers": ["dense", "bm25"] if "hybrid" in options else ["dense"],
            "reranker": "r" if "rerank" in options else "none",
        },
        **({"citable_only": True} if "citable" in options else {}),
    }
    (run / "config.yaml").write_text(json.dumps(config), encoding="utf-8")  # JSON est du YAML
    return run


def test_decide_compares_each_variant_with_the_last_retained_one(tmp_path, capsys):
    ref = make_run(tmp_path, "ref", set())
    better = make_run(tmp_path, "better", set(range(8)))  # 8 gagnées : démontré
    slight = make_run(tmp_path, "slight", set(range(9)))  # 1 de plus que `better` : non démontré
    worse = make_run(tmp_path, "worse", set())  # 8 perdues contre `better`
    results = rejudge.decide(ref, [better, slight, worse])
    assert [(r["run"], r["against"], r["retained"]) for r in results] == [
        ("better", "ref", True), ("slight", "better", False), ("worse", "better", False),
    ]  # fmt: skip
    assert "différence démontrée" in results[0]["reason"]
    assert "pas de différence démontrée" in results[1]["reason"]
    assert "perte démontrée" in results[2]["reason"]
    rejudge.main(["--decide", str(ref), str(better), str(slight)])
    printed = capsys.readouterr().out
    assert "better : retenue" in printed and "slight : refusée" in printed
    assert "configuration retenue : better" in printed
    assert "règle proposée, à confirmer" in printed and "indicatif" not in printed


def test_decide_does_not_retain_on_four_won_questions_despite_the_bootstrap(tmp_path):
    ref = make_run(tmp_path, "ref", set(range(6)), n=10)
    four = make_run(tmp_path, "four", set(range(10)), n=10)  # D-043 : p = 0,125
    assert rejudge.decide(ref, [four])[0]["retained"] is False


# Audit 8 : une variante qui reprend une option déjà refusée n'est pas jugée
def test_decide_refuses_a_variant_built_on_a_refused_option(tmp_path, capsys):
    ref = make_run(tmp_path, "ref", set())
    filtered = make_run(tmp_path, "filtered", set(), options=["citable"])  # refusée
    stacked = make_run(tmp_path, "stacked", set(range(8)), options=["citable", "rerank"])
    with pytest.raises(SystemExit) as stop:
        rejudge.main(["--decide", str(ref), str(filtered), str(stacked)])
    assert stop.value.code == 2
    assert "stacked" in capsys.readouterr().err
    clean = make_run(tmp_path, "clean", set(range(8)), options=["rerank"])
    assert rejudge.decide(ref, [filtered, clean])[1]["retained"] is True


# Audit 9 : D-039 porte sur la recherche, un run de réponse est refusé
def test_decide_refuses_answer_runs(tmp_path, capsys):
    runs = []
    for name in ("a", "b"):
        run = make_run(tmp_path, name, set(), n=0)
        (run / "per_question.csv").write_text("id,a_refuser,refus\nQ1,non,non\n", encoding="utf-8")
        runs.append(str(run))
    with pytest.raises(SystemExit) as stop:
        rejudge.main(["--decide", *runs])
    assert stop.value.code == 2
    assert "run de réponse" in capsys.readouterr().err


# Audit 10 : sous 90 questions, rien n'est « retenu »
def test_decide_says_indicative_and_never_retained_below_90_questions(tmp_path, capsys):
    ref = make_run(tmp_path, "ref", set(), n=89)
    better = make_run(tmp_path, "better", set(range(8)), n=89)
    rejudge.main(["--decide", str(ref), str(better)])
    printed = capsys.readouterr().out
    assert "indicatif, ne décide rien" in printed and "retenue" not in printed
    assert "better : remplirait la règle" in printed


# Audit 11 : gain et perte démontrés ensemble, la variante est refusée
def test_decide_refuses_a_variant_with_a_proven_gain_and_a_proven_loss(tmp_path):
    ref = make_run(tmp_path, "ref", set(), at5=set(range(20, 28)))
    mixed = make_run(tmp_path, "mixed", set(range(8)), at5=set())
    result = rejudge.decide(ref, [mixed])[0]
    assert result["retained"] is False
    assert "perte démontrée sur recall@5" in result["reason"]


def test_decide_signals_a_drop_on_version_questions_without_deciding(tmp_path, capsys):
    ref = make_run(tmp_path, "ref", {20}, version={20, 21})
    better = make_run(tmp_path, "better", set(range(8)), version={20, 21})
    rejudge.main(["--decide", str(ref), str(better)])
    printed = capsys.readouterr().out
    assert "baisse sur les questions version : Q20" in printed
    assert "better : retenue" in printed
