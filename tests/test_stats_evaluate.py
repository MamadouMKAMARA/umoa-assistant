import csv
import hashlib
import json

import pytest
import yaml

from src.stats.evaluate import differences, main
from tests.stats_base import build, value

FIELDS = ["id", "question", "type", "reponse_attendue", "unite", "tolerance", "entites", "sql_reference",
          "tableau", "code_source", "periode", "notes"]
SQL = "SELECT pays, annee, valeur FROM stats WHERE code='INFA0' AND pays='Mali' AND annee=2023"
VALUE = {"id": "Q1", "question": "Inflation au Mali en 2023 ?", "type": "valeur", "unite": "%",
         "reponse_attendue": str(value("INFA0", "D", 2023)), "tolerance": "0.05", "entites": "Mali",
         "sql_reference": SQL, "code_source": "DDDINFA0", "periode": "2023"}
REFUSAL = {"id": "Q2", "question": "Inflation au Mali en 2022 ?", "type": "refus", "tolerance": "",
           "code_source": "DDDINFA0", "periode": "2022", "notes": "donnée absente : valeur écartée"}


@pytest.fixture
def setup(tmp_path):
    build(tmp_path, reasons={("INFA0", "D", 2022): "valeur fausse dans la source"})

    def run(*questions, argv=("--llm", "reference"), llm=None, embed=None):
        path = tmp_path / "questions.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS, restval="")
            writer.writeheader()
            writer.writerows(questions)
        code = main([*argv], llm=llm, stats_dir=tmp_path, questions_path=path,
                    experiments_dir=tmp_path / "experiments", digest=lambda model: "sha-factice", embed=embed)
        folder = tmp_path / "experiments" / f"chiffres-{argv[1]}"
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        with (folder / "per_question.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
        return code, metrics, rows, config

    return run


def test_reference_mode_replays_the_reference_query_and_counts_n_of_n(setup, capsys):
    code, metrics, rows, _ = setup(VALUE, REFUSAL)
    assert code == 0
    assert metrics["global"] == {
        "exactes": "1 sur 1", "fausses": "0 sur 1", "refus_a_tort": "0 sur 1",
        "refus_corrects": "1 sur 1", "refus_mauvais_motif": "0 sur 1", "reponses_a_refuser": "0 sur 1"}
    assert metrics["par_type"]["valeur"]["exactes"] == "1 sur 1"
    assert [row["verdict"] for row in rows] == ["exacte", "refus correct"]
    assert rows[1]["motif"] == "donnée absente"
    assert "1 sur 1" in capsys.readouterr().out


@pytest.mark.parametrize("change, problem", [
    ({"unite": "nombre"}, "unité"),
    ({"entites": "Togo"}, "pays"),
    ({"reponse_attendue": "1.0"}, "valeur"),
    ({"code_source": "DDDPIBN"}, "série"),
])
def test_a_wrong_unit_country_value_or_series_is_false(setup, change, problem):
    code, metrics, rows, _ = setup(VALUE | change)
    assert code == 1  # en mode reference, tout doit passer
    assert metrics["global"]["fausses"] == "1 sur 1"
    assert problem in rows[0]["detail"]


def test_counts_wrong_refusals_and_answers_to_a_question_to_refuse(setup):
    answered = REFUSAL | {"question": "Inflation au Mali en 2023 ?", "periode": "2023"}
    wrong = VALUE | {"question": "Inflation au Mali ?"}
    _, metrics, rows, _ = setup(wrong, answered, argv=("--llm", "none"))
    assert metrics["global"]["refus_a_tort"] == "1 sur 1"
    assert metrics["global"]["reponses_a_refuser"] == "1 sur 1"
    assert [row["verdict"] for row in rows] == ["refus à tort", "réponse à une question à refuser"]


def test_a_subset_is_marked_as_a_trial(setup, capsys):
    code, metrics, rows, config = setup(VALUE, REFUSAL, argv=("--llm", "reference", "--ids", "Q1"))
    assert code == 0 and len(rows) == 1
    assert metrics["essai"] is True and config["essai"] is True
    assert metrics["mention"] == "essai, pas un résultat"
    assert "essai, pas un résultat" in capsys.readouterr().out


def test_the_configuration_names_the_model_the_base_the_prompt_and_the_commit(setup):
    fake = lambda prompt: SQL  # noqa: E731
    _, metrics, _, config = setup(VALUE, argv=("--llm", "ollama", "--model", "petit"), llm=fake)
    assert metrics["essai"] is False
    assert (config["modele"], config["empreinte_modele"]) == ("petit:latest", "sha-factice")
    assert config["date_extraction"] == "2026-01-02"
    assert {"empreinte_base", "version_consigne", "commit"} <= set(config)


def test_does_not_overwrite_an_existing_run(setup):
    setup(VALUE)
    with pytest.raises(SystemExit):
        setup(VALUE)


def test_a_refusal_with_another_reason_is_counted_apart(setup):
    _, metrics, rows, _ = setup(REFUSAL | {"notes": "donnée absente : valeur écartée"},
                                argv=("--llm", "ollama"), llm=lambda prompt: "bonjour")
    assert [row["verdict"] for row in rows] == ["refus, mauvais motif"]
    assert metrics["global"]["refus_corrects"] == "0 sur 1"
    assert metrics["global"]["refus_mauvais_motif"] == "1 sur 1"


@pytest.mark.parametrize("change, problem", [
    ({"periode": "2022"}, "période"),
    ({"type": "classement", "reponse_attendue": "1.0;2.0", "entites": "Togo;Mali"}, "pays"),
])
def test_the_period_and_the_order_of_a_ranking_are_compared(setup, change, problem):
    _, metrics, rows, _ = setup(VALUE | change)
    assert metrics["global"]["fausses"] == "1 sur 1" and problem in rows[0]["detail"]


def test_the_order_of_a_ranking_alone_makes_an_answer_false():
    question = {"type": "classement", "reponse_attendue": "2;1", "entites": "Togo;Mali", "tolerance": "0.1",
                "unite": "%", "code_source": "*INFA0", "periode": "2023"}
    result = {"code": "INFA0", "unite": "%", "valeurs": [2.0, 1.0], "pays": ["Togo", "Mali"], "periodes": ["2023"]}
    assert differences(question, result) == []
    assert any("pays" in text for text in differences(question, result | {"pays": ["Mali", "Togo"]}))


def test_a_wrong_refusal_reports_the_rank_of_the_right_series_apart(setup, capsys):
    unclear = {**VALUE, "id": "Q3", "question": "Vie chère de l'inflation au Mali en 2023 ?"}
    _, metrics, rows, _ = setup(unclear, VALUE, argv=("--llm", "none"))
    assert [row["serie_proposee"] for row in rows] == ["1", ""]
    assert metrics["bonne_serie_proposee"] == "1 sur 1"
    assert metrics["global"]["exactes"] == "1 sur 2" and metrics["global"]["refus_a_tort"] == "1 sur 2"
    assert "bonne série proposée 1 sur 1" in capsys.readouterr().out


def test_the_winning_year_of_a_maximum_is_compared(setup):
    highest = {**VALUE, "question": "Inflation la plus élevée au Mali de 2023 à 2024 ?", "periode": "2024",
               "reponse_attendue": str(value("INFA0", "D", 2024))}
    _, metrics, _, _ = setup(highest, argv=("--llm", "none"))
    assert metrics["global"]["exactes"] == "1 sur 1"
    other = {**highest, "periode": "2023"}
    assert any("période" in problem for problem in differences(other, {
        "code": "INFA0", "unite": "%", "valeurs": [value("INFA0", "D", 2024)], "pays": ["Mali"],
        "periodes": ["2024"]}))


def test_only_refusals_that_can_carry_a_proposal_count_and_the_vectors_are_recorded(setup, tmp_path):
    unclear = {**VALUE, "id": "Q3", "question": "Vie chère de l'inflation au Mali en 2023 ?"}
    excluded = {**VALUE, "id": "Q4", "question": "Inflation au Mali sauf en 2023 ?"}
    (tmp_path / "vecteurs_libelles.npz").write_bytes(b"factice")
    _, metrics, _, config = setup(unclear, excluded, argv=("--llm", "none"), embed=lambda texts: 1 / 0)
    assert metrics["global"]["refus_a_tort"] == "2 sur 2"
    assert metrics["bonne_serie_proposee"].endswith(" sur 1")
    assert config["empreinte_vecteurs"] == hashlib.sha256(b"factice").hexdigest()


def test_errors_are_listed_by_question_type_and_cause_and_tuning_questions_counted_apart(setup, capsys):
    tuning = {**VALUE, "id": "S001"}
    unread = {**VALUE, "id": "S021", "question": "Vie chère de l'inflation au Mali en 2023 ?"}
    other_series = {**VALUE, "id": "S022", "code_source": "DDDPIBN"}
    other_period = {**VALUE, "id": "S023", "periode": "2022"}
    other_reason = REFUSAL | {"id": "S024", "question": "Inflation au Ghana en 2022 ?"}
    answered = REFUSAL | {"id": "S025", "question": "Inflation au Mali en 2023 ?"}
    _, metrics, rows, _ = setup(tuning, unread, other_series, other_period, other_reason, answered,
                                argv=("--llm", "none"))
    assert [row["cause"] for row in rows] == [
        "", "mot non compris", "autre série", "autre période", "refus au mauvais motif",
        "réponse au lieu d'un refus"]
    assert metrics["par_lot"]["réglage"]["exactes"] == "1 sur 1"
    assert metrics["par_lot"]["nouvelles"]["exactes"] == "0 sur 3"
    assert metrics["erreurs"]["valeur"] == {
        "mot non compris": ["S021"], "autre série": ["S022"], "autre période": ["S023"]}
    assert metrics["erreurs"]["refus"] == {
        "refus au mauvais motif": ["S024"], "réponse au lieu d'un refus": ["S025"]}
    printed = capsys.readouterr().out
    assert "nouvelles : " in printed and "erreurs, valeur, autre série : S022" in printed
