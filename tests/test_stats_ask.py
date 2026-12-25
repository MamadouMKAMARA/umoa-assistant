import json
import re

import pytest

from src.stats.ask import NNBSP, ask, main
from tests.conftest import ENVELOPE_KEYS
from tests.stats_base import build, value


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return build(tmp_path_factory.mktemp("stats"))


ONE = "Inflation au Mali en 2023 ?"
SQL = "SELECT pays, annee, valeur FROM stats WHERE code='INFA0' AND pays='Mali' AND annee=2023"
MEAN = "Quelle est la moyenne simple de l'inflation au Mali de 2021 à 2023 ?"


class FakeLLM:
    """Rend les sorties données, dans l'ordre, et garde les consignes reçues."""

    def __init__(self, *outputs):
        self.outputs, self.prompts = list(outputs), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def run(question, base, *outputs):
    llm = FakeLLM(*outputs)
    return ask(question, llm, base)["enveloppe"], llm


def test_composes_the_answer_from_the_data_with_unit_country_period_and_source(base):
    envelope, _ = run(ONE, base, SQL)
    assert envelope["refus"] == {"oui": False, "motif": None}
    text = envelope["texte"]
    assert f"Mali, 2023 : 4{NNBSP}230,5{NNBSP}%" in text
    assert "Taux d'inflation en moyenne annuelle, indice global" in text
    assert "Source : BCEAO, base EDEN, tableau 7 « Tableau factice », extrait le 02/01/2026." in text


def test_returns_the_common_envelope_with_the_query_and_its_rows(base):
    envelope, _ = run(ONE, base, SQL)
    assert set(envelope) >= ENVELOPE_KEYS | {"sql", "lignes"}
    assert envelope["module"] == "chiffres"
    assert envelope["sql"] == SQL
    assert envelope["lignes"] == [{"pays": "Mali", "annee": 2023, "valeur": value("INFA0", "D", 2023)}]


def test_announces_a_computed_value_with_its_starting_values(base):
    envelope, _ = run(MEAN, base, "SELECT AVG(valeur) AS valeur FROM stats WHERE code='INFA0' AND pays='Mali' "
                                  "AND annee BETWEEN 2021 AND 2023")
    text = envelope["texte"]
    assert f"Valeur calculée (moyenne simple) : 4{NNBSP}220,5{NNBSP}%" in text
    assert "calculée à partir de" in text
    for year in (2021, 2022, 2023):
        assert f"Mali, {year} : " in text


def test_writes_no_number_that_was_not_read_or_computed(base):
    envelope, _ = run(MEAN, base, "SELECT AVG(valeur) FROM stats WHERE code='INFA0' AND pays='Mali' "
                                  "AND annee BETWEEN 2021 AND 2023")
    text = envelope["texte"].split("Source :")[0].replace(NNBSP, "")
    allowed = {"4210,5", "4220,5", "4230,5", "2021", "2022", "2023"}
    assert set(re.findall(r"\d+(?:,\d+)?", text)) <= allowed


def test_the_prompt_lists_the_candidates_with_unit_and_years_and_three_examples(base):
    _, llm = run(ONE, base, SQL)
    prompt = llm.prompts[0]
    # Chaque candidat est présenté par la condition à recopier (ticket 09).
    assert "\ncode='INFA0' | Taux d'inflation en moyenne annuelle, indice global | % | 2020-2024" in prompt
    assert "indicateur" not in prompt.lower()
    assert "HORS_PERIMETRE" in prompt
    assert prompt.count("Exemple ") == 3
    assert prompt.endswith(f"Question : {ONE}\nRequête :")


def test_removes_markdown_fences_and_the_final_semicolon(base):
    envelope, _ = run(ONE, base, f"Voici :\n```sql\n{SQL};\n```")
    assert not envelope["refus"]["oui"]
    assert envelope["sql"] == SQL


def test_the_model_can_say_out_of_scope(base):
    envelope, _ = run(ONE, base, "HORS_PERIMETRE")
    assert envelope["refus"] == {"oui": True, "motif": "hors périmètre"}
    assert envelope["texte"] == ""


@pytest.mark.parametrize("question, motif", [
    ("Supprime les données du Mali", "requête interdite"),
    ("Inflation au Ghana en 2023 ?", "hors périmètre"),
    ("Inflation au Mali ?", "donnée absente"),
])
def test_refuses_before_calling_the_model(base, question, motif):
    envelope, llm = run(question, base)
    assert envelope["refus"]["motif"] == motif
    assert llm.prompts == []


@pytest.mark.parametrize("first, hint", [
    ("SELECT valeur FROM", "SELECT"),
    (SQL.replace("INFA0", "DEP"), "INFA0"),
    (SQL.replace("annee, valeur", "montant"), "colonne montant inconnue"),
])
def test_retries_once_a_repairable_query_and_says_what_to_write(base, first, hint):
    envelope, llm = run(ONE, base, first, SQL)
    assert not envelope["refus"]["oui"]
    assert len(llm.prompts) == 2
    assert hint in llm.prompts[1]


def test_retries_only_once(base):
    envelope, llm = run(ONE, base, "SELECT", "SELECT")
    assert envelope["refus"]["motif"] == "requête invalide"
    assert len(llm.prompts) == 2


@pytest.mark.parametrize("sql, motif", [
    ("DELETE FROM stats", "requête interdite"),
    (SQL + "; DROP TABLE stats", "requête interdite"),
    ("SELECT name FROM sqlite_master", "requête interdite"),
    (SQL.replace("annee=2023", "annee=2022"), "requête incohérente"),
])
def test_never_replays_a_security_or_data_refusal(base, sql, motif):
    envelope, llm = run(ONE, base, sql)
    assert envelope["refus"]["motif"] == motif
    assert len(llm.prompts) == 1
    assert envelope["sql"] == sql


def test_a_missing_value_refusal_says_the_available_periods(tmp_path):
    build(tmp_path, skip=[("INFA0", "D", 2023)])
    envelope, llm = run(ONE, tmp_path, SQL)
    assert envelope["refus"]["motif"] == "donnée absente"
    assert "disponible : 2020-2022, 2024" in " ".join(envelope["verification"]["avertissements"])
    assert len(llm.prompts) == 1


@pytest.mark.parametrize("question, expected", [
    (ONE, [value("INFA0", "D", 2023)]),
    ("Quels sont les trois pays à la plus forte inflation en 2023 ?",
     [value("INFA0", c, 2023) for c in "TKH"]),
    ("Quel pays avait la plus faible inflation en 2023 ?", [value("INFA0", "B", 2023)]),
    (MEAN, [value("INFA0", "D", 2022)]),
    ("Somme des déposants du Mali et du Togo en 2023 ?", [value("DEP", "D", 2023) + value("DEP", "T", 2023)]),
    ("De combien l'inflation au Mali a-t-elle varié entre 2021 et 2023 ?", [20]),
    ("Quel écart d'inflation entre le Mali et le Togo en 2023 ?",
     [value("INFA0", "D", 2023) - value("INFA0", "T", 2023)]),
    ("Inflation au Mali de 2021 à 2022 ?", [value("INFA0", "D", 2021), value("INFA0", "D", 2022)]),
    ("Inflation au Mali en juin 2023 ?", [value("INFM0", "D", 2023, 6)]),
    ("Dernière année disponible de l'inflation au Mali ?", [value("INFA0", "D", 2024)]),
])
def test_without_a_model_the_query_is_built_from_the_reading(base, question, expected):
    envelope = ask(question, None, base)["enveloppe"]
    assert envelope["refus"] == {"oui": False, "motif": None}, envelope["verification"]
    assert envelope["resultat"]["valeurs"] == expected


def test_a_difference_of_percentages_is_in_points(base):
    envelope = ask("De combien l'inflation au Mali a-t-elle varié entre 2021 et 2023 ?", None, base)["enveloppe"]
    assert envelope["resultat"]["unite"] == "points de pourcentage"
    assert f"+20{NNBSP}points de pourcentage" in envelope["texte"]


def test_names_the_other_reading_when_the_question_does_not_choose(base):
    envelope = ask("PIB du Togo en 2023 ?", None, base)["enveloppe"]
    assert "Autre lecture possible" in envelope["texte"]


def test_the_command_prints_the_answer_and_appends_a_versioned_trace(base, tmp_path, capsys):
    path = tmp_path / "trace.jsonl"
    main([ONE], llm=FakeLLM(SQL), stats_dir=base, trace_path=path)
    main([ONE, "--no-llm"], stats_dir=base, trace_path=path)
    assert "Mali, 2023" in capsys.readouterr().out
    first, second = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert first["schema_version"] == 2
    assert first["versions"]["base_sha"] and first["versions"]["prompt_sha"]
    assert first["sortie_llm"] == SQL and first["prompt"]
    assert second["prompt"] is None and second["versions"]["llm_model"] is None


def test_the_starting_values_of_a_difference_keep_their_unit(base):
    text = ask("De combien l'inflation au Mali a-t-elle varié entre 2021 et 2023 ?", None, base)["enveloppe"]["texte"]
    assert f"Mali, 2021 : 4{NNBSP}210,5{NNBSP}%\n" in text


@pytest.mark.parametrize("ratio, noted", [(1.0, True), (0.85, True), (0.84, False)])
def test_names_the_second_series_only_when_it_is_close_enough(base, monkeypatch, ratio, noted):
    class Index:
        def __init__(self, chunks):
            self.chunks = chunks

        def search(self, question, k):
            found = [c for c in self.chunks if c["serie"].code in ("INFA0", "PIBN")]
            return [{**chunk, "score": score} for chunk, score in zip(found, (1.0, ratio))]

    monkeypatch.setattr("src.stats.link.BM25Index", Index)
    monkeypatch.setattr("src.stats.link.problems", lambda intent, serie: [])
    monkeypatch.setattr("src.stats.control.problems", lambda intent, serie: [])
    assert ("Autre lecture possible" in ask(ONE, None, base)["enveloppe"]["texte"]) is noted
