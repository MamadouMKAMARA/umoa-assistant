"""Ticket 02 de la phase 4 : schéma SQLite et chargement des tableaux EDEN."""
import hashlib
import re
import sqlite3

import pytest
from stats_pages import block, series, stats_dir

from src.stats import load as ld
from src.stats.download import STATS_DIR, read_csv


def rows(path, query):
    connection = sqlite3.connect(path)
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


def test_reads_french_numbers_and_stops_on_any_other_form_naming_the_cell(tmp_path):
    values = ("1 234,560", "-0,100", "-")
    periods = ("2021", "2022", "2023")
    root = stats_dir(tmp_path / "ok", {"21": [block("SENEGAL", [series(values=values)], periods)]})
    ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT * FROM stats ORDER BY annee") == [
        ("Sénégal", "SR3072A0BP", "Taux d'inflation moyen annuel (IPC) (en %)", 2021, 0, 1234.56, "%"),
        ("Sénégal", "SR3072A0BP", "Taux d'inflation moyen annuel (IPC) (en %)", 2022, 0, -0.1, "%"),
    ]
    assert [c[1] for c in rows(root / "stats.sqlite", "PRAGMA table_info(stats)")] == [
        "pays", "code", "indicateur", "annee", "mois", "valeur", "unite"]
    for bad in ("5.9", "n.d.", ""):
        root = stats_dir(tmp_path / "bad", {"21": [block("SENEGAL", [series(values=(bad,))])]})
        with pytest.raises(ld.LoadError, match="KKKSR3072A0BP, 2023"):
            ld.load(root)


def test_same_observation_in_two_tables_must_be_identical(tmp_path):
    def two_tables(name, second):
        return stats_dir(tmp_path / name, {"21": [block("SENEGAL", [series()])],
                                           "39": [block("SENEGAL", [second])]})

    root = two_tables("same", series())
    ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT COUNT(*) FROM stats") == [(1,)]
    assert rows(root / "bceao.sqlite", "SELECT COUNT(*) FROM indicateur_tableau") == [(2,)]
    for name, second in (("value", series(values=("5,800",))),
                         ("unit", series(unit="FCFA", magnitude="Milliards"))):
        with pytest.raises(ld.LoadError, match="SR3072A0BP"):
            ld.load(two_tables(name, second))


def test_stops_when_a_raw_file_differs_from_the_manifest(tmp_path):
    root = stats_dir(tmp_path, {"21": [block("SENEGAL", [series()])]})
    raw = root / "raw" / "tab_21.html"
    raw.write_bytes(raw.read_bytes().replace(b"5,900", b"9,500"))
    with pytest.raises(ld.LoadError, match="empreinte"):
        ld.load(root)
    assert not (root / "stats.sqlite").exists()


def test_two_codes_cannot_share_a_full_label_and_ambiguous_labels_are_completed(tmp_path):
    # Tableau 39 (IMECO) : « (en % du PIB) » est répété sous plusieurs lignes parentes.
    ambiguous = [series("KKKFP1092A0AP", ("18,000",), "(en % du PIB)"),
                 series("KKKFP1093A0AP", ("17,000",), "(en % du PIB)")]
    root = stats_dir(tmp_path / "bad", {"39": [block("SENEGAL", ambiguous)]})
    with pytest.raises(ld.LoadError, match="FP1092A0AP.*FP1093A0AP"):
        ld.load(root)
    root = stats_dir(tmp_path / "ok", {"39": [block("SENEGAL", ambiguous)]}, libelles=[
        ["FP1092A0AP", "Recettes fiscales, en % du PIB", "%", ""],
        ["FP1093A0AP", "Dépenses courantes, en % du PIB", "%", ""]])
    ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT indicateur FROM stats ORDER BY code") == [
        ("Recettes fiscales, en % du PIB",), ("Dépenses courantes, en % du PIB",)]
    assert rows(root / "bceao.sqlite", "SELECT libelle, libelle_complet FROM indicateur LIMIT 1") == [
        ("(en % du PIB)", "Recettes fiscales, en % du PIB")]


@pytest.mark.parametrize(("unit", "magnitude", "override", "expected"), [
    ("FCFA", "Milliards", "", "milliards de FCFA"),
    ("F CFA", "milliards", "", "milliards de FCFA"),
    ("F. CFA", "Milliars", "", "milliards de FCFA"),
    ("FCFA", "Millions", "", "millions de FCFA"),
    ("Pourcentage", "Aucune", "", "%"),
    ("Pourcentage", "Unites", "", "%"),
    ("fcfa/unité", "aucune", "", "FCFA pour une unité"),
    ("FCFA/ 100 unites", "aucune", "", "FCFA pour 100 unités"),
    ("Unite", "Aucune", "", "nombre"),
    ("Indice", "Aucune", "", "indice"),
    ("FCFA", "Milliards", "points de pourcentage", "points de pourcentage"),
    ("Aucune", "Aucune", "points de service pour 10 000 adultes",
     "points de service pour 10 000 adultes"),
    ("Aucune", "Aucune", "points de service pour 1 000 km²", "points de service pour 1 000 km²"),
])
def test_shows_a_readable_unit_and_keeps_the_source_value(tmp_path, unit, magnitude, override, expected):
    root = stats_dir(
        tmp_path, {"21": [block("SENEGAL", [series(unit=unit, magnitude=magnitude)])]},
        libelles=[["SR3072A0BP", "Libellé", override, ""]])
    ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT valeur, unite FROM stats") == [(5.9, expected)]


@pytest.mark.parametrize(("unit", "magnitude", "override"), [
    ("Aucune", "Aucune", ""),
    ("Tonnes", "Aucune", ""),
    ("FCFA", "Trillions", ""),
    ("FCFA", "Aucune", ""),
    ("Pourcentage", "Trillions", "%"),
    ("Pourcentage", "Aucune", "pourcent"),
])
def test_stops_on_an_unknown_unit_or_magnitude(tmp_path, unit, magnitude, override):
    root = stats_dir(
        tmp_path, {"21": [block("SENEGAL", [series(unit=unit, magnitude=magnitude)])]},
        libelles=[["SR3072A0BP", "Libellé", override, ""]])
    with pytest.raises(ld.LoadError, match="SR3072A0BP"):
        ld.load(root)


def count_non_empty_cells(body: bytes) -> list[tuple[str, int]]:
    """Comptage indépendant du chargeur : (code, colonne) des cellules non vides, lues par regex."""
    cells = []
    for line in body.decode("latin-1").split("<tr")[1:]:
        values = re.findall(r"<td[^>]*>([^<]*)</td>", line.split("</tr>")[0])
        if len(values) > 7 and re.fullmatch(r"[A-Z]{3}\w+", values[0].strip()):
            cells += [(values[0].strip(), i) for i, text in enumerate(values[7:]) if text.strip() != "-"]
    return cells


@pytest.mark.skipif(not (STATS_DIR / "raw").is_dir(), reason="bruts EDEN absents")
def test_real_data_has_one_observation_per_non_empty_cell(tmp_path):
    report = ld.load(STATS_DIR, output_dir=tmp_path)
    distinct = set()
    for table in read_csv(STATS_DIR / "manifeste.csv"):
        cells = count_non_empty_cells((STATS_DIR / "raw" / f"tab_{table['id']}.html").read_bytes())
        assert report.cells[table["id"]] == len(cells)
        # Une même série dans deux tableaux de même fréquence ne fait qu'une observation.
        distinct |= {(code, table["frequence"], i) for code, i in cells}
    assert rows(tmp_path / "bceao.sqlite", "SELECT COUNT(*) FROM observation") == [(len(distinct),)]


def test_series_without_any_label_stays_out_of_stats_and_is_reported(tmp_path):
    root = stats_dir(tmp_path, {"21": [block("SENEGAL", [
        series("KKKSE1494A0AP", label=""), series("KKKSE1495A0AP", label=""), series()])]},
        libelles=[["SE1495A0AP", "Libellé repris à la main", "", ""]])
    report = ld.load(root)
    assert report.unlabelled == ["SE1494A0AP"]
    assert rows(root / "stats.sqlite", "SELECT code FROM stats ORDER BY code") == [
        ("SE1495A0AP",), ("SR3072A0BP",)]
    assert rows(root / "bceao.sqlite", "SELECT COUNT(*) FROM observation") == [(3,)]


INFLATION = [block("SENEGAL", [series(values=("7,400", "3,700", "5,900"))], ("2021", "2022", "2023")),
             block("ENSEMBLE UMOA", [series("ZZZSR3072A0BP", ("3,600", "7,400", "3,700"))],
                   ("2021", "2022", "2023"))]


@pytest.mark.parametrize(("country", "expected"), [
    ("Z", [("K", 2021), ("K", 2022), ("K", 2023), ("Z", 2021)]),
    ("*", [("K", 2021), ("Z", 2021)]),
])
def test_reserved_values_are_marked_in_the_full_base_and_absent_from_stats(tmp_path, country, expected):
    root = stats_dir(tmp_path, {"21": INFLATION},
                     reserves=[["SR3072A0BP", country, "2022", "2023", "", "motif relu"]])
    report = ld.load(root)
    assert rows(root / "bceao.sqlite",
                "SELECT pays, annee FROM observation WHERE motif IS NULL ORDER BY pays, annee") == expected
    assert rows(root / "bceao.sqlite", "SELECT COUNT(*), MIN(motif) FROM observation") == [(6, "motif relu")]
    assert rows(root / "stats.sqlite", "SELECT COUNT(*) FROM stats") == [(len(expected),)]
    assert report.excluded == {("SR3072A0BP", country, 2022, 2023): 6 - len(expected)}


@pytest.mark.parametrize("reserve", [
    ["SR9999A0BP", "Z", "2022", "2023", "", "m"],
    ["SR3072A0BP", "X", "2022", "2023", "", "m"],
    ["SR3072A0BP", "Z", "2023", "2022", "", "m"],
])
def test_stops_on_an_invalid_reserve(tmp_path, reserve):
    root = stats_dir(tmp_path, {"21": INFLATION}, reserves=[reserve])
    with pytest.raises(ld.LoadError, match=reserve[0]):
        ld.load(root)


NAMES = [("COTE D'IVOIRE", "AAA", "Côte d'Ivoire"), ("BENIN", "BBB", "Bénin"),
         ("BURKINA FASO", "CCC", "Burkina Faso"), ("MALI", "DDD", "Mali"), ("NIGER", "HHH", "Niger"),
         ("SENEGAL", "KKK", "Sénégal"), ("GUINEE BISSAU", "SSS", "Guinée-Bissau"),
         ("TOGO", "TTT", "Togo")]


@pytest.mark.parametrize("union", ["UEMOA", "ENSEMBLE UMOA"])
def test_gives_accented_country_names_and_one_name_for_the_union(tmp_path, union):
    headings = [*NAMES, (union, "ZZZ", "UEMOA")]
    # Source accentuée dans la page : vérifie la lecture en ISO-8859-1.
    root = stats_dir(tmp_path, {"21": [
        block(heading, [series(f"{prefix}SR3072A0BP", label="Inflation à la consommation")])
        for heading, prefix, _ in headings]})
    ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT pays, indicateur FROM stats") == [
        (name, "Inflation à la consommation") for _, _, name in headings]
    assert rows(root / "bceao.sqlite", "SELECT nom, est_union FROM pays WHERE code = 'Z'") == [("UEMOA", 1)]
    assert rows(root / "bceao.sqlite", "SELECT COUNT(*), SUM(est_union) FROM pays") == [(9, 1)]
    assert rows(root / "bceao.sqlite", "SELECT id, code, date_extraction FROM tableau") == [
        (21, "T21", "2026-12-25")]


@pytest.mark.parametrize(("heading", "code"), [
    ("GHANA", "GGGSR3072A0BP"),
    ("BENIN", "KKKSR3072A0BP"),
])
def test_stops_on_an_unknown_country_or_a_code_of_another_country(tmp_path, heading, code):
    root = stats_dir(tmp_path, {"21": [block(heading, [series(code)])]})
    with pytest.raises(ld.LoadError, match=code):
        ld.load(root)


def test_stops_on_a_row_with_fewer_cells_than_periods(tmp_path):
    root = stats_dir(tmp_path, {"21": [block("SENEGAL", [series()], ("2022", "2023"))]})
    with pytest.raises(ld.LoadError, match="KKKSR3072A0BP"):
        ld.load(root)


# Tableau 31 (MMI) : ZZZSF3207M0AP, juin et juillet 2023, valeur fausse en juillet selon reserves.csv.
MONTHLY = [block("ENSEMBLE UMOA", [series("ZZZSF3207M0AP", ("5,000", "45145,000"))],
                 ("JUN2023", "JUL2023"))]


def test_a_monthly_reserve_excludes_only_its_month(tmp_path):
    root = stats_dir(tmp_path, {"31": MONTHLY}, reserves=[["SF3207M0AP", "Z", "2023", "2023", "7", "m"]])
    report = ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT annee, mois, valeur FROM stats") == [(2023, 6, 5.0)]
    assert rows(root / "bceao.sqlite", "SELECT mois, motif FROM observation ORDER BY mois") == [
        (6, None), (7, "m")]
    assert report.excluded == {("SF3207M0AP", "Z", 2023, 2023, 7): 1}


@pytest.mark.parametrize("reserve", [
    ["SF3207M0AP", "Z", "2023", "2023", "8", "m"],
    ["SF3207M0AP", "Z", "2024", "2025", "", "m"],
    ["SF3207M0AP", "K", "2023", "2023", "", "m"],
    ["SF3207M0AP", "Z", "2023", "2023", "13", "m"],
])
def test_stops_on_a_reserve_that_targets_no_value(tmp_path, reserve):
    root = stats_dir(tmp_path, {"31": MONTHLY}, reserves=[reserve])
    with pytest.raises(ld.LoadError, match="SF3207M0AP"):
        ld.load(root)


def test_keeps_the_first_reason_when_two_reserves_hit_the_same_value(tmp_path):
    root = stats_dir(tmp_path, {"31": MONTHLY}, reserves=[
        ["SF3207M0AP", "Z", "2023", "2023", "7", "premier"], ["SF3207M0AP", "*", "2023", "2023", "", "second"]])
    ld.load(root)
    assert rows(root / "bceao.sqlite", "SELECT mois, motif FROM observation ORDER BY mois") == [
        (6, "second"), (7, "premier")]


def rewrite_raw(root, table_id, old, new):
    """Altère un brut déjà écrit et remet son empreinte dans le manifeste."""
    raw = root / "raw" / f"tab_{table_id}.html"
    before = raw.read_bytes()
    assert old.encode("latin-1") in before
    after = before.replace(old.encode("latin-1"), new.encode("latin-1"), 1)
    raw.write_bytes(after)
    manifest = root / "manifeste.csv"
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace(hashlib.sha256(before).hexdigest(),
                                     hashlib.sha256(after).hexdigest()), encoding="utf-8")


TWO_ROWS = [block("SENEGAL", [series("KKKSR3060A0BP", label="Alimentation"), series()])]


@pytest.mark.parametrize(("old", "new"), [
    ("</td></tr><tr><td>KKKSR3072A0BP", "</td><tr><td>KKKSR3072A0BP"),  # ligne jamais fermée
    ("<td>BCEAO</td>", "<td>BCEAO</td><table></table>"),  # tableau dans une ligne ouverte
    ("</tr></tbody>", "</tbody>"),  # dernière ligne coupée
    ("<tr><td>KKKSR3072A0BP", "<td>KKKSR3072A0BP"),  # cellules hors de toute ligne
    ("LIBELLE", "INTITULE"),
    ("UNITE DE MESURE</th><th class=\"entetetableau\">MAGNITUDE",
     "MAGNITUDE</th><th class=\"entetetableau\">UNITE DE MESURE"),
    ("</html>", ""),
])
def test_stops_on_a_damaged_page(tmp_path, old, new):
    root = stats_dir(tmp_path, {"21": TWO_ROWS})
    ld.load(root)
    rewrite_raw(root, "21", old, new)
    with pytest.raises(ld.LoadError, match="tab_21"):
        ld.load(root)


@pytest.mark.parametrize("empty", [[], [series("BBBSR3072A0BP", ("-",))]])
def test_stops_on_a_country_table_without_any_observation(tmp_path, empty):
    root = stats_dir(tmp_path, {"21": [block("SENEGAL", [series()]), block("BENIN", empty)]})
    with pytest.raises(ld.LoadError, match="BENIN"):
        ld.load(root)


def orphan(metadata=("", "", "", "", "", "", "")):
    # Forme relevée dans le tableau 31 : métadonnées vides et moins de valeurs que de périodes.
    return [*metadata, "850000,000"]


def test_ignores_and_reports_a_row_whose_seven_metadata_cells_are_empty(tmp_path):
    root = stats_dir(tmp_path, {"31": [block("SENEGAL", [series(), orphan()])]})
    report = ld.load(root)
    assert report.orphans == [("31", 1)]
    assert rows(root / "stats.sqlite", "SELECT COUNT(*) FROM stats") == [(1,)]


@pytest.mark.parametrize("position", [1, 2, 3, 4, 5, 6])
def test_stops_on_a_row_without_code_but_with_some_metadata(tmp_path, position):
    metadata = [""] * 7
    metadata[position] = "FCFA"
    root = stats_dir(tmp_path, {"31": [block("SENEGAL", [series(), orphan(metadata)])]})
    with pytest.raises(ld.LoadError, match="sans code"):
        ld.load(root)


@pytest.mark.parametrize("bad", ["5,9", "5,90", "5,9000", "5,900<sup>1</sup>", "\xb2,000", "5,90\xb2"])
def test_reads_only_numbers_with_exactly_three_decimals_in_ascii_digits(tmp_path, bad):
    root = stats_dir(tmp_path, {"21": [block("SENEGAL", [series(values=(bad,))])]})
    with pytest.raises(ld.LoadError, match="KKKSR3072A0BP, 2023"):
        ld.load(root)


# Demande : Sénégal et Union, de 2022 à 2023.
ASKED = "A*K;Z*2022*2023*1*l"


def senegal_and_union(periods=("2022", "2023"), union_code="ZZZSR3072A0BP", **union):
    return [block("SENEGAL", [series(values=("3,700", "5,900"))], periods),
            block("ENSEMBLE UMOA", [series(union_code, ("7,400", "3,700"), **union)], periods)]


@pytest.mark.parametrize("blocks", [
    senegal_and_union()[:1],  # pays manquant
    senegal_and_union()[1:],  # page de l'Union seule pour un tableau par pays
    [*senegal_and_union(), block("BENIN", [series("BBBSR3072A0BP", ("1,000", "2,000"))],
                                 ("2022", "2023"))],  # pays non demandé
    senegal_and_union(periods=("2021", "2022")),  # années décalées
    senegal_and_union(periods=("2023", "2022")),
])
def test_stops_when_countries_or_periods_differ_from_the_request(tmp_path, blocks):
    ld.load(stats_dir(tmp_path / "ok", {"21": senegal_and_union()}, params=ASKED))
    with pytest.raises(ld.LoadError, match="tab_21"):
        ld.load(stats_dir(tmp_path / "bad", {"21": blocks}, params=ASKED))


@pytest.mark.parametrize("table_id", ["29", "30", "31"])
def test_accepts_a_union_only_page_for_the_union_tables(tmp_path, table_id):
    root = stats_dir(tmp_path, {table_id: senegal_and_union()[1:]}, params=ASKED)
    ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT COUNT(*) FROM stats") == [(2,)]


def test_stops_when_a_code_has_two_labels_depending_on_the_country(tmp_path):
    root = stats_dir(tmp_path, {"21": senegal_and_union(label="Autre libellé")})
    with pytest.raises(ld.LoadError, match="SR3072A0BP"):
        ld.load(root)


def test_keeps_june_and_july_apart_from_page_to_stats(tmp_path):
    root = stats_dir(tmp_path, {"31": [block("ENSEMBLE UMOA", [series("ZZZSF3207M0AP", ("5,000", "5,100"))],
                                             ("JUN2023", "JUL2023"))]})
    ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT annee, mois, valeur FROM stats ORDER BY mois") == [
        (2023, 6, 5.0), (2023, 7, 5.1)]


@pytest.mark.parametrize("failure", ["second base", "rename"])
def test_leaves_both_bases_untouched_when_writing_fails(tmp_path, monkeypatch, failure):
    root = stats_dir(tmp_path, {"21": [block("SENEGAL", [series()])]})
    ld.load(root)
    bases = [root / "bceao.sqlite", root / "stats.sqlite"]
    before = [path.read_bytes() for path in bases]
    rewrite_raw(root, "21", "5,900", "6,000")

    def interrupted(*args, **kwargs):
        raise OSError("interrompu")

    if failure == "rename":
        monkeypatch.setattr(ld.os, "replace", interrupted)
    else:
        class Interrupted(sqlite3.Connection):
            executemany = interrupted

        connect = sqlite3.connect
        monkeypatch.setattr(ld.sqlite3, "connect", lambda path: connect(
            path, factory=Interrupted if "stats.sqlite" in str(path) else sqlite3.Connection))
    with pytest.raises(OSError, match="interrompu"):
        ld.load(root)
    monkeypatch.undo()
    assert [path.read_bytes() for path in bases] == before


def test_metadata_left_empty_for_one_country_is_taken_from_another_and_reported(tmp_path):
    # Tableau 18 (BDP6) : libellé, unité et magnitude de SE1494A0AP sont vides pour certains pays.
    label = "Importations de biens et services"
    empty = series("KKKSE1494A0AP", label="", unit="", magnitude="")
    full = series("ZZZSE1494A0AP", ("7,000",), label, "FCFA", "Milliards")
    for name, blocks in {"empty_first": [block("SENEGAL", [empty]), block("UEMOA", [full])],
                         "empty_last": [block("UEMOA", [full]), block("SENEGAL", [empty])]}.items():
        root = stats_dir(tmp_path / name, {"18": blocks})
        report = ld.load(root)
        assert report.completed == ["SE1494A0AP"]
        assert rows(root / "stats.sqlite", "SELECT indicateur, unite FROM stats ORDER BY pays") == [
            (label, "milliards de FCFA")] * 2
    other = series("KKKSE1494A0AP", label="", unit="FCFA", magnitude="Millions")
    root = stats_dir(tmp_path / "bad", {"18": [block("SENEGAL", [other]), block("UEMOA", [full])]})
    with pytest.raises(ld.LoadError, match="SE1494A0AP"):
        ld.load(root)


def test_an_index_shows_the_base_year_the_source_gives(tmp_path):
    # Tableau 5 (IHPC) : unité « Aucune » ; la page écrit « Base 100=2023 ».
    root = stats_dir(
        tmp_path, {"5": [block("SENEGAL", [series("KKKSR3017A0BP", ("100,000",), "Ensemble", "Aucune")])]},
        libelles=[["SR3017A0BP", "Indice des prix", "indice (2023 = 100)", ""]])
    ld.load(root)
    assert rows(root / "stats.sqlite", "SELECT valeur, unite FROM stats") == [(100.0, "indice (2023 = 100)")]


CALCULATION = re.compile(r"\((?:[^()]*[0-9][ ]?[-+][ ]?[^()]*|[RD][0-9]+|[0-9])\)|^[0-9] ?-")


@pytest.mark.skipif(not (STATS_DIR / "raw").is_dir(), reason="bruts EDEN absents")
def test_every_series_of_the_second_batch_has_a_standalone_label_with_its_proof(tmp_path):
    report = ld.load(STATS_DIR, output_dir=tmp_path)
    second = {table["id"] for table in read_csv(STATS_DIR / "tableaux.csv") if table["lot"] == "2"}
    codes = {code for code, table in rows(tmp_path / "bceao.sqlite",
                                          "SELECT indicateur, tableau FROM indicateur_tableau")
             if str(table) in second}
    first = {code for code, table in rows(tmp_path / "bceao.sqlite",
                                          "SELECT indicateur, tableau FROM indicateur_tableau")
             if str(table) not in second}
    labels = {row["code"]: row for row in read_csv(STATS_DIR / "libelles.csv")}
    assert len(codes - first) == 345 and report.completed == ["SE1494A0AP", "SE1495A0AP"]
    for code in codes - first:
        row = labels[code]
        assert row["libelle_complet"] and row["preuve"].startswith("tableau "), code
        assert not CALCULATION.search(row["libelle_complet"]), row["libelle_complet"]
