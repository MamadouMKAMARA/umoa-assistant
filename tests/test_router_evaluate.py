"""Mesure du routeur (phase 5, ticket 01) : matrice et erreurs, base factice."""
import csv

import pytest

from src.retrieval.index import ROOT
from src.router.evaluate import expected_parts, main
from tests.stats_base import build

ROWS = """id,question,module_attendu,parties_attendues,lot,auteur
T1,Quelle amende risque une banque ?,textes,,a,x
T2,Combien de déposants au Mali en 2022 ?,textes,,a,x
T3,"Combien de déposants au Mali en 2022, et quelle amende risque une banque ?",mixte,textes=quelle amende risque une banque | chiffres = Combien de déposants au Mali en 2022.,a,x
T4,Comment préparer un gâteau ?,aucun,,b,x
"""


@pytest.fixture
def base(tmp_path):
    return build(tmp_path)


def test_prints_matrix_and_errors_with_counts_and_no_percentage(base, tmp_path, capsys):
    path = tmp_path / "q.csv"
    path.write_text(ROWS, encoding="utf-8")
    main(["--questions", str(path), "--lot", "a"], stats_dir=base)
    out = capsys.readouterr().out
    assert "3 questions" in out and "%" not in out
    matrix = {line.split()[0]: line.split()[1:] for line in out.splitlines() if line.startswith(("textes ", "mixte "))}
    assert matrix["textes"] == ["1", "1", "0", "0"] and matrix["mixte"] == ["0", "0", "1", "0"]
    assert "T2 : attendu textes, choisi chiffres" in out
    assert "T3" not in out  # mêmes parties, à la ponctuation près


def test_lists_parts_that_differ_from_the_expected_ones(base, tmp_path, capsys):
    path = tmp_path / "q.csv"
    path.write_text(ROWS.replace("chiffres = Combien de déposants au Mali en 2022.", "chiffres=autre chose"),
                    encoding="utf-8")
    main(["--questions", str(path), "--lot", "a"], stats_dir=base)
    assert "T3 : parties différentes" in capsys.readouterr().out


def test_tuning_lot_holds_the_existing_questions_and_six_mixed_ones():
    def read(name):
        with (ROOT / "eval" / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    rows = [row for row in read("questions_routage.csv") if row["lot"] == "reglage"]
    by_id = {row["id"]: row for row in rows}
    # Les 20 premières questions chiffrées : les suivantes (lot 2) sont postérieures au routeur.
    existing = read("questions.csv") + read("questions_chiffres.csv")[:20]
    assert len(existing) == 50 and all(by_id[row["id"]]["question"] == row["question"] for row in existing)
    mixed = [row for row in rows if row["id"].startswith("M")]
    assert len(mixed) == 6 and len(rows) == 56
    assert all(set(expected_parts(row["parties_attendues"])) == {"chiffres", "textes"} for row in mixed)


def test_unknown_lot_is_an_error(base, tmp_path, capsys):
    path = tmp_path / "q.csv"
    path.write_text(ROWS, encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        main(["--questions", str(path), "--lot", "inconnu"], stats_dir=base)
    assert stopped.value.code == 2 and "lot inconnu" in capsys.readouterr().err


def test_counts_every_error_and_compares_the_text_part_too(base, tmp_path, capsys):
    path = tmp_path / "q.csv"
    path.write_text(ROWS.replace("une banque | chiffres", "autre chose | chiffres"), encoding="utf-8")
    main(["--questions", str(path), "--lot", "a"], stats_dir=base)
    out = capsys.readouterr().out
    assert "2 erreur(s)" in out and "T3 : parties différentes" in out
