"""Ticket 07 de la phase 4 : contrôle de qualité. L'outil signale, il n'exclut rien."""
import sqlite3

import pytest
from stats_pages import block, series, stats_dir

from src.stats import load as ld
from src.stats import quality as qa
from src.stats.download import STATS_DIR

YEARS = ("2019", "2020", "2021", "2022", "2023")
HEADINGS = {"AAA": "COTE D'IVOIRE", "BBB": "BENIN", "CCC": "BURKINA FASO", "DDD": "MALI",
            "HHH": "NIGER", "KKK": "SENEGAL", "SSS": "GUINEE BISSAU", "TTT": "TOGO",
            "ZZZ": "ENSEMBLE UMOA"}


def text(value):
    return "-" if value is None else f"{value:.3f}".replace(".", ",")


def pages(data: dict, periods=YEARS, **meta):
    """`data` : {code complet: valeurs} ; un bloc par pays."""
    countries = dict.fromkeys(code[:3] for code in data)
    return [block(HEADINGS[prefix], [
        series(code, [text(v) for v in values], **{"label": f"Série {code[3:]}", **meta})
        for code, values in data.items() if code[:3] == prefix], periods) for prefix in countries]


def signals(tmp_path, tables: dict, rule: str, **kwargs):
    root = stats_dir(tmp_path, tables, **kwargs)
    ld.load(root)
    return [(s.code, s.pays, s.annee, s.mois) for s in qa.check(root).signals if s.regle == rule]


PIB = {"unit": "FCFA", "magnitude": "Milliards"}


def test_flags_a_percentage_outside_minus_1000_to_1000(tmp_path):
    data = {"KKKSR3072A0BP": [-1000, 1000, 1000.001, -1436.41, 5]}
    assert signals(tmp_path, {"21": pages(data)}, "pourcentage_hors_bornes") == [
        ("SR3072A0BP", "K", 2021, 0), ("SR3072A0BP", "K", 2022, 0)]


def test_flags_a_tenfold_jump_between_two_years_of_the_same_sign_for_rates(tmp_path):
    rate = {"KKKSF3100A0GP": [50, 500, 500, 51, -510]}
    amount = {"KKKSR1015A0BP": [50, 500, 500, 51, 510]}
    tables = {"30": pages(rate, unit="FCFA/unite"), "3": pages(amount, **PIB)}
    assert signals(tmp_path, tables, "saut_x10") == [("SF3100A0GP", "K", 2020, 0)]


def test_flags_three_zeros_in_a_row_shared_by_all_countries(tmp_path):
    data = {"KKKSF4004A0AP": [0, 0, 0, 5, 0], "BBBSF4004A0AP": [0, 0, 0, 0, 0],
            "KKKSF4006A0AP": [0, 0, 5, 0, 0], "BBBSF4006A0AP": [0, 0, 5, 0, 0]}
    assert signals(tmp_path, {"36": pages(data)}, "zeros_partages") == [
        ("SF4004A0AP", c, year, 0) for c in "BK" for year in (2019, 2020, 2021)]


def test_flags_a_gdp_ratio_more_than_two_points_from_parent_over_gdp(tmp_path):
    # Forme du tableau IMECO : la ligne « en % du PIB » suit sa ligne parente.
    def line(code, values, unit, magnitude, label):
        return series(code, [text(v) for v in values], label=label, unit=unit, magnitude=magnitude)

    rows = [
        line("KKKSR1015A0BP", [1000] * 5, "F. CFA", "Milliards", "PIB"),
        line("KKKFP1004A0AP", [180000] * 5, "FCFA", "Millions", "Recettes fiscales"),
        line("KKKFP1092A0AP", [18, 20, 20.001, 15.999, 16], "Pourcentage", "Aucune",
             "Recettes fiscales, en % du PIB"),
    ]
    assert signals(tmp_path, {"39": [block("SENEGAL", rows, YEARS)]}, "ratio_pib") == [
        ("FP1092A0AP", "K", 2021, 0), ("FP1092A0AP", "K", 2022, 0)]


EIGHT = ["AAA", "BBB", "CCC", "DDD", "HHH", "KKK", "SSS", "TTT"]


def test_flags_a_union_amount_far_from_the_sum_of_the_eight_countries(tmp_path):
    data = {f"{p}SR1015A0BP": [10, 10, 10, 10, 10] for p in EIGHT}
    data["TTTSR1015A0BP"] = [10, 10, 10, 10, None]  # somme incomplète : pas de contrôle
    data["ZZZSR1015A0BP"] = [80, 120, 121, 39, 500]
    assert signals(tmp_path, {"3": pages(data, **PIB)}, "union_vs_somme") == [
        ("SR1015A0BP", "Z", 2021, 0), ("SR1015A0BP", "Z", 2022, 0)]


def test_flags_a_level_eight_times_off_both_neighbours_but_not_balances(tmp_path):
    level = {"AAASR1015A0BP": [800, 800, 100, 800, 800], "BBBSR1015A0BP": [100, 100, 100, 799, 100],
             "CCCSR1015A0BP": [100, 801, 100, None, 1]}
    balance = {"AAASE1400A0AP": [800, 100, 800, -100, 5]}
    tables = {"3": pages({**level, **balance}, **PIB)}
    assert signals(tmp_path, tables, "rupture_voisines") == [
        ("SR1015A0BP", "A", 2021, 0), ("SR1015A0BP", "C", 2020, 0)]


def test_flags_three_zeros_in_a_row_for_one_country_when_the_series_has_other_values(tmp_path):
    data = {"KKKSR1015A0BP": [0, 0, 0, 5, 0], "BBBSR1015A0BP": [0, 0, 5, 0, 0],
            "KKKSR1016A0BP": [0, 0, 0, 0, 0]}
    assert signals(tmp_path, {"3": pages(data, **PIB)}, "zeros_pays") == [
        ("SR1015A0BP", "K", year, 0) for year in (2019, 2020, 2021)]


def test_flags_an_annual_exchange_rate_more_than_5_percent_from_its_twelve_months(tmp_path):
    months = [f"{m}{year}" for year in (2021, 2022, 2023)
              for m in ("JAN", "FEV", "MAR", "AVR", "MAI", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")]
    monthly = [100] * 36
    monthly[35] = None  # 2023 : onze mois seulement, pas de contrôle
    rate = {"unit": "FCFA/unite"}
    tables = {
        "30": pages({"ZZZSF3100A0GP": [105, 105.001, 200]}, ("2021", "2022", "2023"),
                    label="Cours du dollar US, moyenne annuelle", **rate),
        "29": pages({"ZZZSF3102M0GP": monthly}, months,
                    label="Cours du dollar US, moyenne mensuelle", **rate),
    }
    assert signals(tmp_path, tables, "cours_annuel_vs_mensuel") == [("SF3100A0GP", "Z", 2022, 0)]


# Deux signalements de même règle, un seul couvert par la réserve ; une réserve que rien ne retrouve.
RESERVES = [["SR3072A0BP", "K", "2021", "2021", "", "relu"],
            ["SR3072A0BP", "K", "2023", "2023", "", "aucune règle"]]
OUT_OF_BOUNDS = {"KKKSR3072A0BP": [5, 5, 1500, -1500, 5], "BBBSR3072A0BP": [5, 5, 2000, 5, 5]}


def test_says_which_signals_are_already_reserved_and_which_reserves_are_not_found(tmp_path):
    root = stats_dir(tmp_path, {"21": pages(OUT_OF_BOUNDS)}, reserves=RESERVES)
    ld.load(root)
    result = qa.check(root)
    assert [(s.code, s.pays, s.annee, s.valeur, s.regle, s.reserve) for s in result.signals
            if s.regle == "pourcentage_hors_bornes"] == [
        ("SR3072A0BP", "B", 2021, 2000.0, "pourcentage_hors_bornes", False),
        ("SR3072A0BP", "K", 2021, 1500.0, "pourcentage_hors_bornes", True),
        ("SR3072A0BP", "K", 2022, -1500.0, "pourcentage_hors_bornes", False),
    ]
    assert [row["motif"] for row in result.unmatched] == ["aucune règle"]


def test_prints_only_new_signals_writes_all_to_csv_and_never_touches_reserves(tmp_path, capsys):
    root = stats_dir(tmp_path, {"21": pages(OUT_OF_BOUNDS)}, reserves=RESERVES)
    ld.load(root)
    reserves = (root / "reserves.csv").read_bytes()
    output = tmp_path / "tous.csv"
    qa.main(["--csv", str(output)], stats_dir=root)
    printed = capsys.readouterr().out
    assert "pourcentage_hors_bornes : 2 nouveaux sur 3" in printed
    assert "SR3072A0BP,B,2021,0,2000.0,pourcentage_hors_bornes" in printed
    assert "SR3072A0BP,K,2021,0" not in printed
    assert "non retrouvée : SR3072A0BP K 2023-2023" in printed
    written = output.read_text(encoding="utf-8").splitlines()
    assert written[0] == "code,pays,annee,mois,valeur,regle,reserve"
    assert "SR3072A0BP,K,2021,0,1500.0,pourcentage_hors_bornes,oui" in written
    assert len(written) - 1 == len(qa.check(root).signals)
    assert written[1:] == sorted(written[1:])
    assert (root / "reserves.csv").read_bytes() == reserves


@pytest.mark.skipif(not (ld.STATS_DIR / "raw").is_dir(), reason="bruts EDEN absents")
def test_real_data_replays_the_five_first_reserves(tmp_path):
    ld.load(ld.STATS_DIR, output_dir=tmp_path)
    name = "reserves.csv"
    (tmp_path / name).write_bytes((ld.STATS_DIR / name).read_bytes())
    result = qa.check(tmp_path)
    found = {(s.code, s.pays) for s in result.signals if s.reserve}
    for reserve in (("SF1582A0AP", "Z"), ("SF1583A0AP", "Z"), ("SF1535A0AP", "Z"),
                    ("SF3161A0GP", "Z"), ("SF3172A0GP", "Z")):
        assert reserve in found
    assert result.signals == qa.check(tmp_path).signals


@pytest.mark.skipif(not (STATS_DIR / "stats.sqlite").exists(), reason="stats.sqlite absent")
@pytest.mark.parametrize("condition", [
    # position extérieure globale du Mali saisie en millions, déclarée en milliards
    "code LIKE 'SE20%' AND pays='Mali' AND annee BETWEEN 2005 AND 2017",
    # un encours de crédits ne peut pas être négatif (série « Stock »)
    "code BETWEEN 'SF2258A0AP' AND 'SF2401A0AP' AND valeur < 0",
    # Guinée-Bissau 2002 : les 12 fonctions sont sous l'indice global, ce qu'une moyenne interdit
    "code LIKE 'SR30%' AND code < 'SR3060' AND code <> 'SR3017A0BP' AND pays='Guinée-Bissau' AND annee=2002",
    # certificats de dépôt : 0,000 pour tous les pays et tous les mois
    "code='SF2140M0AP'",
    # impôts directs et impôts sur le commerce extérieur d'un État : jamais nuls
    "code IN ('FP1009A0AP', 'FP1014A0AP') AND valeur = 0",
    # centrale des risques : toutes les séries d'un pays à 0 une année entière
    "code BETWEEN 'SF2258A0AP' AND 'SF2401A0AP' AND ((pays='Mali' AND annee=2009) "
    "OR (pays='Guinée-Bissau' AND annee IN (2016, 2019)))",
    # financement total de l'État : porte le signe du solde à partir de 2016
    "code='FP1055A0AP'",
    # position extérieure : « autres avoirs de réserve » de l'Union en 2022 au-dessus des avoirs de réserves
    "code LIKE 'SE20%' AND pays='UEMOA' AND annee=2022",
    # taux d'intérêt : jamais exactement nul
    "code LIKE 'SF21%M0%' AND valeur = 0",
])
def test_the_proven_wrong_values_of_the_second_batch_are_out_of_stats(condition):
    connection = sqlite3.connect(STATS_DIR / "stats.sqlite")
    try:
        assert connection.execute(f"SELECT COUNT(*) FROM stats WHERE {condition}").fetchone() == (0,)
    finally:
        connection.close()


def lines(table, rows, periods=YEARS, unit="FCFA", magnitude="Milliards"):
    """`rows` : (code complet, libellé, valeurs) ; un bloc par pays, un seul tableau."""
    countries = dict.fromkeys(code[:3] for code, *_ in rows)
    return {table: [block(HEADINGS[prefix], [
        series(code, [text(v) for v in values], label=label, unit=unit, magnitude=magnitude)
        for code, label, values in rows if code[:3] == prefix], periods) for prefix in countries]}


def test_drops_the_whole_investment_position_of_a_country_year_where_a_part_exceeds_its_total(tmp_path):
    rows = [("KKKSE2000A0AP", "Actifs", [100, 100, 100, 100, 100]),
            ("KKKSE2001A0AP", "Actifs - Directs", [40, 101, 900, -900, None]),
            ("KKKSE2016A0AP", "Passifs", [70, 70, 70, 70, 70]),
            ("BBBSE2000A0AP", "Actifs", [10, 10, 10, 10, 10])]
    assert signals(tmp_path, lines("46", rows), "peg_partie_sur_total") == [
        (code, "K", year, 0) for code in ("SE2000A0AP", "SE2001A0AP", "SE2016A0AP") for year in (2021, 2022)]


def test_drops_an_interest_rate_written_as_exactly_zero(tmp_path):
    rows = [("KKKSF2100M0AP", "Taux des crédits", [7, 0, 7, 0.001, None])]
    tables = lines("35", rows, unit="Pourcentage", magnitude="Aucune")
    assert signals(tmp_path, tables, "taux_nul") == [("SF2100M0AP", "K", 2020, 0)]


def test_drops_a_rate_over_20_percent_and_three_times_the_median_of_the_neighbouring_months(tmp_path):
    months = [f"{m}2023" for m in ("JAN", "FEV", "MAR", "AVR", "MAI", "JUN", "JUL", "AUG")]
    rows = [("KKKSF2100M0AP", "Taux A", [7, 7, 7, 30, 0, 0, 0, 7]),  # isolée ; les zéros ne comptent pas
            ("KKKSF2101M0AP", "Taux B", [7, 7, 7, 20, 7, 7, 7, 7]),  # 3 fois la médiane, mais pas plus de 20
            ("KKKSF2102M0AP", "Taux C", [15, 15, 15, 30, 15, 15, 15, 15])]  # plus de 20, mais 2 fois
    tables = lines("35", rows, periods=months, unit="Pourcentage", magnitude="Aucune")
    assert signals(tmp_path, tables, "taux_isole") == [("SF2100M0AP", "K", 2023, 4)]


REVENUE = ("KKKFP1002A0AP", "Recettes totales", [1000, 1000, 1000, 1000, 1000])


def test_drops_a_tofe_zero_next_to_a_value_over_one_percent_of_revenue_even_at_the_end(tmp_path):
    rows = [REVENUE,
            ("KKKFP1014A0AP", "Impôts directs", [200, 0, 0, 0, 0]),  # suite de zéros jusqu'à la fin
            ("KKKFP1086A0AP", "Privatisations", [0, 0, 10, 0, 10.5]),  # 10 = 1 % : pas dépassé
            ("KKKFP1015A0AP", "Recettes non fiscales", [0, 0, 50, 60, 70])]  # zéros avant la série
    assert signals(tmp_path, lines("2", rows), "tofe_zero") == [
        ("FP1014A0AP", "K", year, 0) for year in (2020, 2021, 2022, 2023)] + [
        ("FP1015A0AP", "K", year, 0) for year in (2019, 2020)] + [("FP1086A0AP", "K", 2022, 0)]


def test_drops_the_union_tofe_total_when_a_state_is_missing_or_the_sum_is_over_10_percent_away(tmp_path):
    rows = [(f"{p}FP1002A0AP", "Recettes totales", [1000] * 5) for p in EIGHT]
    rows += [(f"{p}FP1020A0AP", "Dons", [10] * 5) for p in EIGHT]
    rows += [("ZZZFP1020A0AP", "Dons", [80, 88, 89, 71, 80])]
    rows += [(f"{p}FP1014A0AP", "Impôts directs", [100] * 5) for p in EIGHT[1:]]
    rows += [("AAAFP1014A0AP", "Impôts directs", [100, 100, 100, 100, 0]),
             ("ZZZFP1014A0AP", "Impôts directs", [800, 800, 800, 800, 700])]
    assert signals(tmp_path, lines("2", rows), "union_tofe") == [
        ("FP1014A0AP", "Z", 2023, 0), ("FP1020A0AP", "Z", 2021, 0), ("FP1020A0AP", "Z", 2022, 0)]


EXCLUDING_RULES = ("peg_partie_sur_total", "taux_nul", "taux_isole", "tofe_zero", "union_tofe")


@pytest.mark.skipif(not (STATS_DIR / "bceao.sqlite").exists(), reason="bceao.sqlite absent")
def test_every_value_proposed_by_the_excluding_rules_has_been_reviewed_into_reserves():
    result = qa.check(STATS_DIR)
    assert [s for s in result.signals if s.regle in EXCLUDING_RULES and not s.reserve][:5] == []


# Nombre de valeurs écartées par motif (ses 40 premiers caractères) : un écart se relit avant d'être admis.
EXCLUDED = {
    "la source écrit zéro pour un taux d'inté": 4929,
    'position extérieure : une partie dépasse': 1946,
    'la source écrit zéro pour tous les pays ': 1162,
    'la source écrit zéro pour un poste impor': 775,
    'agrégat UEMOA écarté : il manque un État': 336,
    'Mali : la source déclare des milliards m': 334,
    'toutes les branches de la centrale des r': 255,
    'signe changeant dans la source : à parti': 225,
    'la source écrit zéro pour toutes les ann': 152,
    "importations écrites en négatif jusqu'en": 84,
    'à partir de 2016, la source recopie des ': 81,
    "montant de l'Union sans rapport avec la ": 66,
    "consommations publique et privée de l'Un": 52,
    'tableau 14, montants de 2010 sans rappor': 44,
    'encours de crédits négatif, impossible p': 41,
    'la source écrit 0,000 plusieurs années d': 40,
    'libellé vide dans la source, et niveau m': 26,
    'les douze fonctions de 2002 sont toutes ': 12,
    'valeur isolée, non vérifiable : très au-': 12,
    "l'unité déclarée est « 100 unités », mai": 8,
    'valeurs écrites en rapport (2,39) et non': 4,
    'la source donne des montants (34 319,3 ;': 3,
    '4,27 et 3,33 FCFA, entre 508,4 en 2007 e': 2,
    'moyenne annuelle de la source supérieure': 2,
    'la source écrit 1436,41 % ; agios sur en': 1,
    'la source écrit 45 145 % pour ce mois, e': 1,
}


@pytest.mark.skipif(not (STATS_DIR / "bceao.sqlite").exists(), reason="bceao.sqlite absent")
def test_the_number_of_excluded_values_by_reason_is_frozen():
    connection = sqlite3.connect(STATS_DIR / "bceao.sqlite")
    try:
        rows = connection.execute("SELECT substr(motif, 1, 40), COUNT(*) FROM observation "
                                  "WHERE motif IS NOT NULL AND motif <> '' GROUP BY 1").fetchall()
    finally:
        connection.close()
    assert dict(rows) == EXCLUDED
