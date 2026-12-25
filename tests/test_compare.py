"""Tests de la comparaison de deux runs par bootstrap apparié (`src/eval/compare.py`, D-037).

Les runs sont fabriqués : un dossier avec un `per_question.csv` minuscule (format de
`experiments/README.md`). Aucun contenu réglementaire.
"""
import csv
import json

import pytest

from src.eval.compare import compare_runs, main, wilson_interval

COLUMNS = ["id", "type_question", "difficulte", "attendus", "trouves@10",
           "recall@5", "recall@10", "first_hit_rank", "first_losing_stage"]  # fmt: skip


def make_run(tmp_path, name, rows, attendus=None):
    """rows : liste de (id, recall@5, recall@10, first_hit_rank) ; recall vide = refus.

    `attendus` : {id: valeur} pour fixer la colonne `attendus` ; par défaut `T:<id>`.
    """
    attendus = attendus or {}
    run_dir = tmp_path / name
    run_dir.mkdir()
    with open(run_dir / "per_question.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for qid, r5, r10, rank in rows:
            writer.writerow({"id": qid, "attendus": attendus.get(qid, f"T:{qid}"), "recall@5": r5, "recall@10": r10, "first_hit_rank": rank})
    return run_dir


ROWS = [("Q1", 1.0, 1.0, 1), ("Q2", 0.0, 0.5, 7), ("Q3", 0.0, 0.0, ""), ("Q4", 1.0, 1.0, 2)]


# 1. Deux runs identiques : écart nul, intervalle qui contient 0, pas de différence démontrée
def test_identical_runs_show_no_demonstrated_difference(tmp_path):
    a = make_run(tmp_path, "a", ROWS)
    b = make_run(tmp_path, "b", ROWS)
    result = compare_runs(a, b)
    metric = result["metrics"]["recall@10"]
    assert metric["delta"] == 0.0
    assert metric["ci_low"] <= 0.0 <= metric["ci_high"]
    assert metric["conclusion"] == "pas de différence démontrée"


# 2. Un run qui gagne toutes les questions : l'intervalle exclut 0
def test_run_winning_every_question_shows_demonstrated_difference(tmp_path):
    # 6 questions gagnées : le minimum pour que le test des signes passe (D-043)
    a = make_run(tmp_path, "a", [(f"Q{i}", 0.0, 0.0 if i % 2 else 0.5, "") for i in range(6)])
    b = make_run(tmp_path, "b", [(f"Q{i}", 0.0, 1.0, 1) for i in range(6)])
    metric = compare_runs(a, b)["metrics"]["recall@10"]
    assert metric["delta"] > 0
    assert metric["ci_low"] > 0
    assert metric["conclusion"] == "différence démontrée"


# 3a. Même graine : même intervalle
def test_same_seed_gives_same_interval(tmp_path):
    a = make_run(tmp_path, "a", ROWS)
    b = make_run(tmp_path, "b", [("Q1", 1.0, 1.0, 1), ("Q2", 1.0, 1.0, 2), ("Q3", 0.0, 0.0, ""),
                                 ("Q4", 0.0, 0.5, 5)])  # fmt: skip
    first = compare_runs(a, b, seed=7)["metrics"]
    second = compare_runs(a, b, seed=7)["metrics"]
    assert first == second


# 3b. Questions différentes : refus avec un message qui nomme les différences
def test_runs_with_different_questions_are_refused(tmp_path):
    a = make_run(tmp_path, "a", ROWS)
    b = make_run(tmp_path, "b", ROWS[:3] + [("Q9", 1.0, 1.0, 1)])
    with pytest.raises(ValueError, match="Q4.*Q9|Q9.*Q4"):
        compare_runs(a, b)


# 4. La sortie donne, par métrique, les questions gagnées et perdues, plus graine et tirages
def test_output_lists_won_lost_questions_seed_and_draws(tmp_path):
    a = make_run(tmp_path, "a", [("Q1", 1.0, 1.0, 1), ("Q2", 0.0, 0.5, 7), ("Q3", 0.0, 0.0, "")])
    b = make_run(tmp_path, "b", [("Q1", 0.0, 0.5, 4), ("Q2", 1.0, 1.0, 2), ("Q3", 0.0, 0.0, "")])
    result = compare_runs(a, b, seed=42)
    assert result["seed"] == 42
    assert result["n_boot"] == 10_000  # valeur par défaut
    assert result["n_questions"] == 3
    assert set(result["metrics"]) == {"recall@5", "recall@10", "reciprocal_rank"}
    recall10 = result["metrics"]["recall@10"]
    assert recall10["won"] == ["Q2"]  # 0,5 -> 1,0
    assert recall10["lost"] == ["Q1"]  # 1,0 -> 0,5 ; Q3 inchangée n'est ni gagnée ni perdue
    rr = result["metrics"]["reciprocal_rank"]
    assert rr["won"] == ["Q2"]  # rang 7 -> 2 : 1/7 -> 1/2
    assert rr["lost"] == ["Q1"]  # rang 1 -> 4 : 1 -> 1/4
    assert rr["delta"] == pytest.approx(((1 / 2 - 1 / 7) + (1 / 4 - 1)) / 3)



# Renforcement (a) : décalage constant, l'appariement donne un intervalle sans largeur
def test_paired_bootstrap_on_constant_shift_gives_zero_width_interval(tmp_path):
    values_a, values_b = [0.0, 0.75] * 3, [0.25, 1.0] * 3
    a = make_run(tmp_path, "a", [(f"Q{i}", 0.0, v, "") for i, v in enumerate(values_a)])
    b = make_run(tmp_path, "b", [(f"Q{i}", 0.0, v, "") for i, v in enumerate(values_b)])
    m = compare_runs(a, b)["metrics"]["recall@10"]
    assert (m["ci_low"], m["ci_high"]) == (0.25, 0.25)
    assert m["conclusion"] == "différence démontrée"


# Renforcement (b) : une ligne de refus dans les deux runs n'est pas comptée
def test_refusal_row_in_both_runs_is_not_counted(tmp_path):
    a = make_run(tmp_path, "a", ROWS + [("Q5", "", "", "")])
    b = make_run(tmp_path, "b", ROWS + [("Q5", "", "", "")])
    assert compare_runs(a, b)["n_questions"] == 4


# Renforcement (c) : rang vide d'un seul côté = rang réciproque 0 de ce côté
def test_empty_rank_on_one_side_counts_as_zero_reciprocal_rank(tmp_path):
    a = make_run(tmp_path, "a", [("Q1", 0.0, 0.0, ""), ("Q2", 1.0, 1.0, 1)])
    b = make_run(tmp_path, "b", [("Q1", 1.0, 1.0, 2), ("Q2", 1.0, 1.0, 1)])
    rr = compare_runs(a, b)["metrics"]["reciprocal_rank"]
    assert rr["delta"] == pytest.approx(0.25)  # (1/2 - 0 + 1 - 1) / 2
    assert rr["won"] == ["Q1"]


# Renforcement (d) : recall@5 est lu dans sa propre colonne
def test_recall_at_5_is_read_from_its_own_column(tmp_path):
    a = make_run(tmp_path, "a", [("Q1", 0.0, 1.0, 8), ("Q2", 1.0, 1.0, 1)])
    b = make_run(tmp_path, "b", [("Q1", 1.0, 1.0, 3), ("Q2", 1.0, 1.0, 1)])
    metrics = compare_runs(a, b)["metrics"]
    assert metrics["recall@5"]["delta"] == pytest.approx(0.5)
    assert metrics["recall@10"]["delta"] == 0.0


# Renforcement (e) : les bornes sont des percentiles, pas le min et le max des tirages
def test_interval_bounds_are_percentiles_not_extremes(tmp_path):
    a = make_run(tmp_path, "a", [(f"Q{i}", 0.0, 0.0, "") for i in range(10)])
    b = make_run(tmp_path, "b", [("Q0", 0.0, 1.0, 1)] + [(f"Q{i}", 0.0, 0.0, "") for i in range(1, 10)])
    m = compare_runs(a, b)["metrics"]["recall@10"]
    # 1 question sur 10 gagne : la moyenne tirée vaut k/10, k suivant Binomiale(10 ; 0,1) ;
    # P(k >= 4) = 0,013 < 2,5 % <= P(k >= 3) = 0,070, donc la borne haute vaut 0,3.
    assert m["ci_low"] == 0.0
    assert m["ci_high"] == pytest.approx(0.3)


# Audit 3+4 : mêmes identifiants et mêmes `attendus` sur toutes les lignes, refus compris
def test_runs_with_same_ids_but_different_expected_articles_are_refused(tmp_path):
    a = make_run(tmp_path, "a", ROWS)
    b = make_run(tmp_path, "b", ROWS, attendus={"Q2": "T:autre"})
    with pytest.raises(ValueError, match="Q2"):
        compare_runs(a, b)


def test_refusal_row_present_in_only_one_run_is_refused(tmp_path):
    a = make_run(tmp_path, "a", ROWS + [("Q5", "", "", "")])
    b = make_run(tmp_path, "b", ROWS)
    with pytest.raises(ValueError, match="Q5"):
        compare_runs(a, b)


def test_refusal_rows_with_different_expected_are_refused(tmp_path):
    a = make_run(tmp_path, "a", ROWS + [("Q5", "", "", "")])
    b = make_run(tmp_path, "b", ROWS + [("Q5", "", "", "")], attendus={"Q5": "T:autre"})
    with pytest.raises(ValueError, match="Q5"):
        compare_runs(a, b)


# Audit 5 : une seule liste de questions tirée par répétition, pour toutes les métriques
def test_interval_does_not_depend_on_metric_order(tmp_path):
    values_a = [0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0, 0.5]
    values_b = [1.0, 0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    a = make_run(tmp_path, "a", [(f"Q{i}", v, v, "") for i, v in enumerate(values_a)])
    b = make_run(tmp_path, "b", [(f"Q{i}", v, v, "") for i, v in enumerate(values_b)])
    metrics = compare_runs(a, b, seed=5)["metrics"]
    # recall@5 et recall@10 ont les mêmes valeurs : avec les mêmes tirages, même intervalle
    assert (metrics["recall@5"]["ci_low"], metrics["recall@5"]["ci_high"]) == (
        metrics["recall@10"]["ci_low"], metrics["recall@10"]["ci_high"])  # fmt: skip


# Audit 6 : entrées invalides
def test_non_positive_draw_count_is_refused(tmp_path):
    a, b = make_run(tmp_path, "a", ROWS), make_run(tmp_path, "b", ROWS)
    with pytest.raises(ValueError, match="n_boot"):
        compare_runs(a, b, n_boot=0)


def test_runs_without_scored_question_are_refused(tmp_path):
    a = make_run(tmp_path, "a", [("Q1", "", "", "")])
    b = make_run(tmp_path, "b", [("Q1", "", "", "")])
    with pytest.raises(ValueError, match="aucune question notée"):
        compare_runs(a, b)


def test_duplicate_question_id_is_refused(tmp_path):
    a = make_run(tmp_path, "a", ROWS + [("Q1", 1.0, 1.0, 1)])
    b = make_run(tmp_path, "b", ROWS)
    with pytest.raises(ValueError, match="Q1"):
        compare_runs(a, b)


def test_missing_per_question_csv_tells_to_regenerate_the_run(tmp_path):
    a = make_run(tmp_path, "a", ROWS)
    (tmp_path / "vide").mkdir()
    with pytest.raises(ValueError, match="régénérer"):
        compare_runs(a, tmp_path / "vide")


# Audit 7 : la commande
def test_command_prints_seed_draws_and_three_metrics(tmp_path, capsys):
    a, b = make_run(tmp_path, "a", ROWS), make_run(tmp_path, "b", ROWS)
    main([str(a), str(b), "--seed", "3", "--n-boot", "200"])
    out = capsys.readouterr().out
    assert "graine 3" in out and "200 tirages" in out
    for name in ("recall@5", "recall@10", "rang réciproque (MRR)"):
        assert name in out


# Renforcement : la graine est bien utilisée (deux graines donnent deux tirages différents)
def test_different_seeds_give_different_draws(tmp_path):
    values_a = [0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0, 0.5]
    values_b = [1.0, 0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    a = make_run(tmp_path, "a", [(f"Q{i}", v, v, "") for i, v in enumerate(values_a)])
    b = make_run(tmp_path, "b", [(f"Q{i}", v, v, "") for i, v in enumerate(values_b)])
    first = compare_runs(a, b, n_boot=30, seed=1)["metrics"]["recall@10"]
    second = compare_runs(a, b, n_boot=30, seed=2)["metrics"]["recall@10"]
    assert (first["ci_low"], first["ci_high"]) != (second["ci_low"], second["ci_high"])


def _runs_with_wins(tmp_path, n_won, n_questions=20):
    """Deux runs : B gagne `n_won` questions sur recall@10 (0 -> 1), le reste à égalité."""
    a = make_run(tmp_path, "a", [(f"Q{i}", 0.0, 0.0, "") for i in range(n_questions)])
    b_rows = [(f"Q{i}", 0.0, 1.0 if i < n_won else 0.0, "") for i in range(n_questions)]
    return a, make_run(tmp_path, "b", b_rows)


# D-043 point 1 : 4 gagnées, 0 perdue : l'IC exclut 0 mais p = 0,125, donc pas démontrée
def test_four_wins_no_loss_is_not_demonstrated_despite_bootstrap_interval(tmp_path):
    a, b = _runs_with_wins(tmp_path, 4)
    m = compare_runs(a, b)["metrics"]["recall@10"]
    assert m["ci_low"] > 0  # le bootstrap seul conclurait
    assert m["p_value"] == pytest.approx(0.125)  # 2 * (1/2)^4
    assert m["conclusion"] == "pas de différence démontrée"


# D-043 point 2 : 6 gagnées, 0 perdue : p = 0,03125 et IC qui exclut 0, donc démontrée
def test_six_wins_no_loss_is_demonstrated(tmp_path):
    a, b = _runs_with_wins(tmp_path, 6)
    m = compare_runs(a, b)["metrics"]["recall@10"]
    assert m["ci_low"] > 0
    assert m["p_value"] == pytest.approx(0.03125)  # 2 * (1/2)^6
    assert m["conclusion"] == "différence démontrée"


# D-043 point 3 : égalités écartées, aucune gagnée ni perdue : p = 1
def test_all_ties_give_p_value_one(tmp_path):
    a, b = _runs_with_wins(tmp_path, 0)
    m = compare_runs(a, b)["metrics"]["recall@10"]
    assert m["p_value"] == 1.0
    assert m["won"] == [] and m["lost"] == []


# D-043 point 4 : la sortie dict porte p et gagnées/perdues pour chaque métrique
def test_output_has_p_value_and_win_loss_for_every_metric(tmp_path):
    a, b = _runs_with_wins(tmp_path, 6)
    for m in compare_runs(a, b)["metrics"].values():
        assert {"p_value", "won", "lost"} <= m.keys()


# D-043 point 4 : la commande affiche p et gagnées/perdues pour chaque métrique
def test_command_prints_p_value_and_win_loss_per_metric(tmp_path, capsys):
    a, b = _runs_with_wins(tmp_path, 6)
    main([str(a), str(b), "--n-boot", "200"])
    lines = [x for x in capsys.readouterr().out.splitlines() if "écart" in x and "IC95" in x]
    assert len(lines) == 3
    assert all("p = " in x and "gagnées" in x and "perdues" in x for x in lines)
    assert any("p = 0.031" in x and "gagnées 6, perdues 0" in x for x in lines)


# --- Runs de réponse (ticket 09) : refus à tort, une BAISSE est un gain ---

ANSWER_COLUMNS = ["id", "type_question", "a_refuser", "refus", "motif",
                  "marqueurs", "marqueurs_valides"]  # fmt: skip


def make_answer_run(tmp_path, name, rows, mixed=None):
    """rows : liste de (id, a_refuser, refus) en « oui »/« non ».

    `mixed` : {id: « oui »/« non »} ajoute la colonne `reponse_mixte` en fin de fichier.
    """
    run_dir = tmp_path / name
    run_dir.mkdir()
    columns = ANSWER_COLUMNS + (["reponse_mixte"] if mixed is not None else [])
    with open(run_dir / "per_question.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for qid, to_refuse, refused in rows:
            row = {"id": qid, "a_refuser": to_refuse, "refus": refused}
            if mixed is not None:
                row["reponse_mixte"] = mixed.get(qid, "non")
            writer.writerow(row)
    return run_dir


def answerable(refused: str) -> list[tuple]:
    """Questions à répondre Q0, Q1, ... : une lettre par question, « o » refusée, « n » répondue."""
    return [(f"Q{i}", "non", "oui" if c == "o" else "non") for i, c in enumerate(refused)]


# 09.1 : écart B - A du refus à tort ; refusée en A et répondue en B = gagnée
def test_answer_runs_compare_wrongful_refusals_where_a_drop_is_a_gain(tmp_path):
    a = make_answer_run(tmp_path, "a", answerable("ooooooonnn"))
    b = make_answer_run(tmp_path, "b", answerable("nnnnnnnonn"))
    result = compare_runs(a, b)
    metric = result["metrics"]["refus_a_tort"]
    assert metric["delta"] == pytest.approx(-0.6)  # 1/10 - 7/10
    assert metric["won"] == [f"Q{i}" for i in range(7)]
    assert metric["lost"] == ["Q7"]
    assert metric["ci_high"] < 0
    assert metric["p_value"] == pytest.approx(0.0703125)  # 2 * (1 + 8) / 2^8
    assert metric["conclusion"] == "pas de différence démontrée"
    assert result["n_questions"] == 10


# 09.2a : les questions à refuser sont hors du refus à tort (dénominateur)
def test_questions_to_refuse_are_excluded_from_wrongful_refusals(tmp_path):
    to_refuse = [("R1", "oui", "oui"), ("R2", "oui", "non")]
    a = make_answer_run(tmp_path, "a", answerable("oonn") + to_refuse)
    b = make_answer_run(tmp_path, "b", answerable("nnnn") + [("R1", "oui", "non"), ("R2", "oui", "oui")])
    result = compare_runs(a, b)
    metric = result["metrics"]["refus_a_tort"]
    assert result["n_questions"] == 4
    assert metric["delta"] == pytest.approx(-0.5)  # 0/4 - 2/4
    assert metric["won"] == ["Q0", "Q1"] and metric["lost"] == []


# 09.2b : des questions différentes arrêtent la comparaison, avec leurs identifiants
def test_answer_runs_with_different_questions_are_refused(tmp_path):
    a = make_answer_run(tmp_path, "a", answerable("onn"))
    b = make_answer_run(tmp_path, "b", answerable("on") + [("Q9", "non", "non")])
    with pytest.raises(ValueError, match="Q2.*Q9"):
        compare_runs(a, b)


# 09.2c : une question « à refuser » dans un run et pas dans l'autre arrête la comparaison
def test_answer_runs_with_different_to_refuse_flag_are_refused(tmp_path):
    a = make_answer_run(tmp_path, "a", [("Q0", "non", "oui"), ("Q1", "non", "non")])
    b = make_answer_run(tmp_path, "b", [("Q0", "non", "oui"), ("Q1", "oui", "non")])
    with pytest.raises(ValueError, match="a_refuser.*Q1"):
        compare_runs(a, b)


# 09.2d : aucune question à répondre : message clair, pas de division par zéro
def test_answer_runs_without_answerable_question_are_refused(tmp_path):
    a = make_answer_run(tmp_path, "a", [("R1", "oui", "oui")])
    b = make_answer_run(tmp_path, "b", [("R1", "oui", "oui")])
    with pytest.raises(ValueError, match="aucune question à répondre"):
        compare_runs(a, b)


# 09.1 (affichage) : la commande dit qu'une baisse est un gain et ce que « gagnées » désigne
def test_command_says_that_a_drop_in_wrongful_refusals_is_a_gain(tmp_path, capsys):
    a = make_answer_run(tmp_path, "a", answerable("ooooooonnn"))
    b = make_answer_run(tmp_path, "b", answerable("nnnnnnnonn"))
    main([str(a), str(b), "--n-boot", "200"])
    out = capsys.readouterr().out
    assert "écart = B - A" in out and "une baisse est un gain" in out
    assert "gagnées = refusées en A, répondues en B" in out
    assert "refus à tort: écart -0.600" in out
    assert "gagnées 7, perdues 1" in out


# D-049 : `reponse_mixte` présente dans les deux runs : « refus ou mixte » est aussi comparé
def test_refusal_or_mixed_is_compared_when_both_runs_have_the_column(tmp_path):
    # A refuse Q0 et Q1 ; en B, Q0 devient une réponse mixte et Q1 une vraie réponse
    a = make_answer_run(tmp_path, "a", answerable("oonn"), mixed={})
    b = make_answer_run(tmp_path, "b", answerable("nnnn"), mixed={"Q0": "oui", "Q3": "oui"})
    metrics = compare_runs(a, b)["metrics"]
    assert metrics["refus_a_tort"]["won"] == ["Q0", "Q1"]
    either = metrics["refus_ou_mixte"]
    assert either["delta"] == 0.0  # 2/4 - 2/4
    assert either["won"] == ["Q1"] and either["lost"] == ["Q3"]


# D-049 : colonne absente d'un des runs : ignorée sans erreur
def test_mixed_column_missing_in_one_run_is_ignored(tmp_path):
    a = make_answer_run(tmp_path, "a", answerable("on"))
    b = make_answer_run(tmp_path, "b", answerable("nn"), mixed={"Q1": "oui"})
    assert set(compare_runs(a, b)["metrics"]) == {"refus_a_tort"}


# D-049 (affichage) : « gagnées » a un sens propre pour « refus ou mixte »
def test_command_labels_refusal_or_mixed(tmp_path, capsys):
    a = make_answer_run(tmp_path, "a", answerable("oonn"), mixed={})
    b = make_answer_run(tmp_path, "b", answerable("nnnn"), mixed={"Q0": "oui"})
    main([str(a), str(b), "--n-boot", "200"])
    out = capsys.readouterr().out
    assert "refus ou réponse mixte: écart" in out
    assert "Gagnées pour « refus ou réponse mixte » : refusées ou mixtes en A, ni l'un ni l'autre en B" in out


# 09.3 : intervalle de Wilson à 95 % (valeurs de référence), borné à [0, 1]
def test_wilson_interval_matches_reference_values_and_stays_in_bounds():
    assert wilson_interval(10, 28) == pytest.approx((0.207, 0.542), abs=5e-4)
    low, high = wilson_interval(0, 28)
    assert low == 0.0 and high == pytest.approx(0.121, abs=5e-4)
    low, high = wilson_interval(28, 28)
    assert low == pytest.approx(0.879, abs=5e-4) and high == 1.0


# 09.3 : chaque run a son taux de refus à tort et son intervalle, dans le résultat et à l'écran
def test_each_answer_run_shows_its_wrongful_refusal_rate_with_wilson_interval(tmp_path, capsys):
    a = make_answer_run(tmp_path, "a", answerable("o" * 10 + "n" * 18))
    b = make_answer_run(tmp_path, "b", answerable("n" * 28))
    rates = compare_runs(a, b)["metrics"]["refus_a_tort"]
    assert (rates["rate_a"]["count"], rates["rate_a"]["n"]) == (10, 28)
    assert rates["rate_b"]["count"] == 0
    main([str(a), str(b), "--n-boot", "200"])
    out = capsys.readouterr().out
    assert "A : 10/28 = 35.7 %, IC95 % Wilson [20.7 % ; 54.2 %]" in out
    assert "B : 0/28 = 0.0 %, IC95 % Wilson [0.0 % ; 12.1 %]" in out


# 09.4 : un run de recherche et un run de réponse ne se comparent pas, dans les deux sens
@pytest.mark.parametrize("search_first", [True, False])
def test_search_run_and_answer_run_are_not_compared(tmp_path, search_first):
    search = make_run(tmp_path, "search", ROWS)
    answer = make_answer_run(tmp_path, "answer", answerable("onnn"))
    pair = (search, answer) if search_first else (answer, search)
    with pytest.raises(ValueError, match="run de recherche.*run de réponse"):
        compare_runs(*pair)


def add_machine(run_dir, **machine):
    (run_dir / "metrics.json").write_text(json.dumps({"machine": machine}), encoding="utf-8")


def _answer_pair(tmp_path):
    return [make_answer_run(tmp_path, name, answerable("onnn")) for name in ("a", "b")]


# 09.5 : puces différentes : avertissement affiché, la comparaison se fait quand même (D-020)
def test_different_hardware_between_answer_runs_is_warned_not_refused(tmp_path, capsys):
    a, b = _answer_pair(tmp_path)
    add_machine(a, cpu_model="Apple M1")
    add_machine(b, cpu_model="x86_64")
    main([str(a), str(b), "--n-boot", "200"])
    out = capsys.readouterr().out
    assert "AVERTISSEMENT : matériel différent (A : Apple M1 ; B : x86_64)" in out
    assert "refus à tort: écart" in out


# 09.5 : même puce ; mémoire, système et versions différents : aucun avertissement
def test_same_hardware_with_other_differences_is_not_warned(tmp_path):
    a, b = _answer_pair(tmp_path)
    add_machine(a, cpu_model="x86_64", memory_gb=251.5, os="Linux-node01", ollama_version="0.40.14")
    add_machine(b, cpu_model="x86_64", memory_gb=503.0, os="Linux-node02", ollama_version="0.40.16")
    assert compare_runs(a, b)["warnings"] == []


# 09.5 : empreinte absente (pas de metrics.json, ou pas de clé `machine`) : avertissement distinct
@pytest.mark.parametrize("metrics_json", [None, "{}"])
def test_missing_machine_fingerprint_has_its_own_warning(tmp_path, metrics_json):
    a, b = _answer_pair(tmp_path)
    add_machine(a, cpu_model="Apple M1")
    if metrics_json:
        (b / "metrics.json").write_text(metrics_json, encoding="utf-8")
    (warning,) = compare_runs(a, b)["warnings"]
    assert "empreinte de machine absente (run B)" in warning
    assert "matériel différent" not in warning


# 09.5 : les comparaisons de recherche ne changent pas, même sur des machines différentes
def test_search_comparison_has_no_machine_warning(tmp_path):
    a, b = make_run(tmp_path, "a", ROWS), make_run(tmp_path, "b", ROWS)
    add_machine(a, cpu_model="Apple M1")
    add_machine(b, cpu_model="x86_64")
    result = compare_runs(a, b)
    assert set(result) == {"n_questions", "seed", "n_boot", "metrics"}


# 09.5 : sous Linux la puce peut être vide ; Mac contre cluster reste un matériel différent
def test_mac_versus_linux_without_chip_name_is_different_hardware(tmp_path):
    a, b = _answer_pair(tmp_path)
    add_machine(a, cpu_model="Apple M1", os="macOS-26.3-arm64")
    add_machine(b, cpu_model="", os="Linux-5.15-x86_64")
    (warning,) = compare_runs(a, b)["warnings"]
    assert "matériel différent" in warning


# 09.5 : empreinte présente mais puce vide des deux côtés : « non vérifiable », pas « absente »
def test_empty_chip_name_is_not_reported_as_missing_fingerprint(tmp_path):
    a, b = _answer_pair(tmp_path)
    add_machine(a, cpu_model="", os="Linux-5.15-node01")
    add_machine(b, cpu_model="", os="Linux-6.1-node02")
    (warning,) = compare_runs(a, b)["warnings"]
    assert "puce non renseignée (run A et B)" in warning
    assert "absente" not in warning


# 09.1 : une baisse nette et sans perte est démontrée (intervalle entièrement négatif)
def test_clear_drop_in_wrongful_refusals_is_demonstrated(tmp_path):
    a = make_answer_run(tmp_path, "a", answerable("oooooonnnn"))
    b = make_answer_run(tmp_path, "b", answerable("n" * 10))
    metric = compare_runs(a, b)["metrics"]["refus_a_tort"]
    assert metric["ci_high"] < 0
    assert metric["p_value"] == pytest.approx(0.03125)  # 2 * (1/2)^6
    assert metric["conclusion"] == "différence démontrée"


# 09.5, D-020 : deux cartes différentes derrière le même processeur ne sont pas la même machine
def test_different_gpus_behind_the_same_processor_are_warned(tmp_path):
    a, b = _answer_pair(tmp_path)
    add_machine(a, cpu_model="x86_64", os="Linux-node01", gpu="Carte factice P")
    add_machine(b, cpu_model="x86_64", os="Linux-node02", gpu="Carte factice Q")
    (warning,) = compare_runs(a, b)["warnings"]
    assert "matériel différent (A : Carte factice P Linux ; B : Carte factice Q Linux)" in warning


def test_same_gpu_on_two_nodes_is_not_warned(tmp_path):
    a, b = _answer_pair(tmp_path)
    add_machine(a, cpu_model="x86_64", os="Linux-node01", gpu="Carte factice P")
    add_machine(b, cpu_model="autre", os="Linux-node02", gpu="Carte factice P")
    assert compare_runs(a, b)["warnings"] == []
