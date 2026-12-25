"""Propositions de séries (ticket 09, D-061) : embedding factice, base factice."""
import json
import sqlite3

import numpy as np
import pytest

from src.stats.ask import ask, french, main
from src.stats.download import STATS_DIR
from src.stats.link import Intent, link
from src.stats.match import plain, series
from src.stats.propose import build_vectors, load_vectors, propose, reformulate
from tests.stats_base import build, value

# Un axe par mot : le « sens » factice d'un texte est la liste des mots qu'il contient.
AXES = ["inflation", "alimentation", "deposants", "constants", "nominale", "glissement", "vie"]


def embed(texts):
    """« vie chère » est proche de l'alimentation ; aucun appel à un modèle."""
    rows = []
    for text in texts:
        words = plain(text).split()
        row = [float(axis in words) for axis in AXES] + [0.01]
        if "vie" in words:
            row[AXES.index("alimentation")] = 1.0
        rows.append(row)
    return np.array(rows)


@pytest.fixture
def base(tmp_path):
    return build(tmp_path)


def test_stored_label_vectors_are_rejected_once_the_labels_change(base, capsys):
    build_vectors(base, embed)
    codes, vectors = load_vectors(base)
    assert "DEP" in codes and len(codes) == len(vectors)
    with sqlite3.connect(base / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET indicateur = 'Nombre de clients' WHERE code = 'DEP'")
    assert load_vectors(base) is None
    assert "libellés ont changé" in capsys.readouterr().err


def codes(proposals):
    return [p.code for p in proposals]


def test_proposes_at_most_five_series_by_meaning_without_places_and_years(base):
    build_vectors(base, embed)
    asked = []

    def spy(texts):
        asked.extend(texts)
        return embed(texts)

    found = propose("La vie chère au Mali en 2023 ?", spy, base)
    assert codes(found)[0] == "INFALIM" and len(found) == 5
    assert "Mali" not in asked[0] and "2023" not in asked[0] and "vie" in asked[0]
    assert found[0].question == "Taux d'inflation en moyenne annuelle de la fonction alimentation : Mali, 2023"


def test_keeps_one_of_two_twin_series_according_to_the_asked_period(base):
    build_vectors(base, embed)
    year = codes(propose("La vie chère au Mali en 2023 ?", embed, base))
    month = codes(propose("La vie chère au Mali en juin 2023 ?", embed, base))
    assert "INFA0" in year and "INFM0" not in year
    assert month == ["INFM0"]


def not_read_back(stats_dir):
    """Les séries dont la question reformulée n'est pas relue à l'identique."""
    failed = []
    for serie in series(stats_dir):
        period = (2023, 6 if serie.mensuelle else 0)
        for countries in (["Mali"], ["Côte d'Ivoire", "Guinée-Bissau", "UEMOA"]):
            intent = link(reformulate(serie.libelle, Intent(pays=countries, periodes=[period])), stats_dir)
            read = (intent.refus, [c.code for c in intent.candidats], intent.pays, intent.periodes)
            if read != (None, [serie.code], countries, [period]):
                failed.append((serie.code, serie.libelle))
    return failed


def test_every_series_of_the_fake_base_can_be_asked_back(base):
    assert not_read_back(base) == []


@pytest.mark.skipif(not (STATS_DIR / "stats.sqlite").exists(), reason="stats.sqlite absent")
def test_every_loaded_series_can_be_asked_back():
    assert not_read_back(STATS_DIR) == []


def reading(intent):
    return (intent.pays, intent.periodes, intent.depuis, intent.operation, intent.sens, intent.n)


@pytest.mark.parametrize("question", [
    "Quels sont les trois pays à la plus forte vie chère en 2023 ?",
    "Quel pays avait la plus faible vie chère en 2023 ?",
    "Classement du Mali, du Togo et du Niger pour la vie chère en 2023 ?",
    "Moyenne simple de la vie chère au Mali de 2021 à 2023 ?",
    "De combien la vie chère au Mali a-t-elle varié entre 2021 et 2023 ?",
    "Quel écart de vie chère entre le Mali et l'UEMOA en 2023 ?",
    "Vie chère au Mali et au Togo depuis 2021 ?",
    "Vie chère au Mali en 2020 et 2023 ?",
    "Vie chère au Mali de janvier 2023 à mars 2023 ?",
])
def test_the_proposed_question_keeps_countries_periods_and_operation(base, question):
    build_vectors(base, embed)
    first = propose(question, embed, base)[0]
    assert "vie" not in plain(first.question).split()
    assert reading(link(first.question, base)) == reading(link(question, base))


def test_without_a_period_the_proposed_question_asks_for_the_latest_year(base):
    build_vectors(base, embed)
    first = propose("La vie chère au Mali ?", embed, base)[0]
    assert first.question.endswith(" : Mali, dernière année disponible")
    assert link(first.question, base).derniere


def test_a_sum_is_never_proposed_on_a_series_of_rates(base):
    build_vectors(base, embed)
    found = propose("Somme de la vie chère du Mali et du Togo en 2023 ?", embed, base)
    assert sorted(codes(found)) == ["DEP", "PIBC", "PIBN"]
    assert reading(link(found[0].question, base)) == reading(
        link("Somme de la vie chère du Mali et du Togo en 2023 ?", base))


@pytest.mark.parametrize("question", ["La vie chère au Ghana en 2023 ?", "Le taux directeur en 2023 ?"])
def test_proposes_nothing_outside_the_area_or_for_data_not_loaded(base, question):
    assert propose(question, embed, base) == []


def test_a_series_that_cannot_be_read_back_is_not_proposed(base):
    with sqlite3.connect(base / "stats.sqlite") as connection:
        connection.execute("UPDATE stats SET indicateur = (SELECT indicateur FROM stats WHERE code = 'PIBN') "
                           "WHERE code = 'PIBC'")
    build_vectors(base, embed)
    assert not {"PIBN", "PIBC"} & set(codes(propose("La vie chère au Mali en 2023 ?", embed, base)))


UNCLEAR = "La vie chère au Mali en 2023 ?"


def test_without_vectors_the_proposals_come_from_the_word_search(base, capsys):
    found = propose("Les déposants fidèles au Mali en 2023 ?", embed, base)
    assert codes(found) == ["DEP"]
    assert "vecteurs absents" in capsys.readouterr().err


@pytest.mark.parametrize("question, motif", [
    (UNCLEAR, "hors périmètre"),  # presque aucun mot reconnu
    ("Inflation de la vie chère au Mali en 2023 ?", "question non comprise"),
])
def test_both_refusals_for_lack_of_a_series_carry_proposals_without_any_figure(base, question, motif):
    build_vectors(base, embed)
    envelope = ask(question, None, base, embed)["enveloppe"]
    assert envelope["refus"]["motif"] == motif
    assert envelope["propositions"][0]["code"] == "INFALIM"
    assert set(envelope["propositions"][0]) == {"code", "libelle", "question"}
    assert envelope["resultat"] is None and envelope["texte"] == "" and envelope["lignes"] == []


def test_no_proposal_for_a_missing_value(base):
    envelope = ask("Inflation au Mali ?", None, base, embed)["enveloppe"]
    assert envelope["refus"]["motif"] == "donnée absente" and envelope["propositions"] == []


def test_the_command_lists_the_proposals_and_asks_the_chosen_one(base, tmp_path, capsys):
    build_vectors(base, embed)
    path = tmp_path / "trace.jsonl"
    main([UNCLEAR, "--no-llm"], stats_dir=base, trace_path=path, embed=embed)
    listed = capsys.readouterr().out
    assert "1. Taux d'inflation en moyenne annuelle de la fonction alimentation : Mali, 2023" in listed
    assert "--choix" in listed and "Séries proches" not in listed
    main([UNCLEAR, "--no-llm", "--choix", "1"], stats_dir=base, trace_path=path, embed=embed)
    assert f"Mali, 2023 : {french(value('INFALIM', 'D', 2023))}" in capsys.readouterr().out
    last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    listed = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert last["choix"] == {"question_initiale": UNCLEAR, "numero": 1, "trace_id_liste": listed["trace_id"]}


def test_a_choice_outside_the_list_is_rejected(base, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([UNCLEAR, "--no-llm", "--choix", "9"], stats_dir=base, trace_path=tmp_path / "t.jsonl", embed=embed)
    assert "--choix" in capsys.readouterr().err


@pytest.mark.parametrize("question", [
    "La vie chère au Mali en 2030 ?",
    "Inflation au Mali en 2030 ?",
    "Inflation au Mali en juin 1990 ?",
    "Inflation au Mali depuis 2030 ?",
])
def test_a_period_outside_the_base_gets_the_available_years_and_no_proposal(base, question):
    build_vectors(base, embed)
    envelope = ask(question, None, base, embed)["enveloppe"]
    assert envelope["refus"]["motif"] == "donnée absente"
    assert envelope["propositions"] == [] and not envelope["proposable"]
    assert "de 2020 à 2024" in envelope["verification"]["avertissements"][0]
    assert propose(question, embed, base) == []
