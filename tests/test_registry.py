"""Tests du registre des textes (`src/registry.py`, ticket 01 de la phase 2, D-016).

Le registre se lit dans `corpus/inventaire.csv`. Les inventaires incohérents sont fabriqués
dans `tmp_path` ; seul le premier test lit le vrai inventaire.
"""
import hashlib
from pathlib import Path

import pytest

from src.registry import RegistryError, load_registry

ROOT = Path(__file__).resolve().parent.parent
INVENTORY = ROOT / "corpus" / "inventaire.csv"


# 1. Le vrai inventaire
def test_real_inventory_loads_with_six_texts_statuses_dates_and_fingerprint():
    registry = load_registry(INVENTORY)
    assert sorted(registry.ids()) == [f"LBC-0{i}" for i in range(1, 7)]
    abrogated = registry["LBC-05"]
    assert (abrogated["statut"], abrogated["remplace_par"]) == ("abrogé", "LBC-03")
    in_force = registry["LBC-01"]
    assert (in_force["statut"], in_force["remplace_par"]) == ("en vigueur", "")
    # Les dates sont rendues telles quelles, en texte.
    assert in_force["date_adoption"] == "2023-04 (version du texte modèle, à vérifier)"
    assert in_force["date_entree_vigueur"] == "propre à chaque État"
    assert registry["LBC-02"]["date_entree_vigueur"] == "2023-12-21"
    lbc03 = registry["LBC-03"]
    assert lbc03["emetteur"] == "BCEAO (Gouverneur)"
    assert lbc03["type"] == "instruction"
    assert lbc03["numero"] == "001-03-2025"
    assert "établissements de crédit" in lbc03["assujettis"]
    assert registry.sha256 == hashlib.sha256(INVENTORY.read_bytes()).hexdigest()


def _write_inventory(tmp_path, *rows):
    """Inventaire minuscule : en-tête puis une ligne `id,statut,remplace_par` par texte."""
    path = tmp_path / "inventaire.csv"
    path.write_text("\n".join(["id,statut,remplace_par", *rows]) + "\n", encoding="utf-8")
    return path


# 2. Identifiant en double
def test_duplicate_id_is_refused_naming_the_line_and_the_id_field(tmp_path):
    path = _write_inventory(tmp_path, "T-1,en vigueur,", "T-2,en vigueur,", "T-1,en vigueur,")
    with pytest.raises(RegistryError, match=r"ligne 4.*champ « id »"):
        load_registry(path)


# 3. remplace_par inconnu
def test_unknown_replacement_is_refused_naming_the_line_and_the_remplace_par_field(tmp_path):
    path = _write_inventory(tmp_path, "T-1,en vigueur,", "T-2,abrogé,LBC-99")
    with pytest.raises(RegistryError, match=r"ligne 3.*champ « remplace_par ».*LBC-99"):
        load_registry(path)


# 4. Statut hors des valeurs admises
@pytest.mark.parametrize("status", ["abrogee", ""])
def test_status_outside_the_allowed_values_is_refused_naming_the_line_and_the_statut_field(
    tmp_path, status
):
    path = _write_inventory(tmp_path, "T-1,en vigueur,", f"T-2,{status},")
    with pytest.raises(RegistryError, match=r"ligne 3.*champ « statut »"):
        load_registry(path)


# Quatrième contrôle : un texte ne se remplace pas lui-même
def test_text_replaced_by_itself_is_refused_naming_the_line_and_the_remplace_par_field(tmp_path):
    path = _write_inventory(tmp_path, "T-0,en vigueur,", "T-1,abrogé,T-1")
    with pytest.raises(RegistryError, match=r"ligne 3, champ « remplace_par ».*se remplacer lui-même"):
        load_registry(path)


# Lecture robuste (audit du ticket 01)
def test_inventory_starting_with_a_utf8_bom_reads_normally(tmp_path):
    path = tmp_path / "inventaire.csv"
    path.write_bytes("﻿id,statut,remplace_par\nT-1,en vigueur,\n".encode("utf-8"))
    assert load_registry(path).ids() == ["T-1"]


@pytest.mark.parametrize("missing", ["id", "statut", "remplace_par"])
def test_missing_mandatory_column_is_refused_naming_line_1_and_the_column(tmp_path, missing):
    columns = [c for c in ("id", "statut", "remplace_par") if c != missing]
    path = tmp_path / "inventaire.csv"
    path.write_text(",".join(columns) + "\n" + ",".join("x" for _ in columns) + "\n", encoding="utf-8")
    with pytest.raises(RegistryError, match=rf"ligne 1, champ « {missing} » absent de l'en-tête"):
        load_registry(path)


def test_file_that_is_not_utf8_is_refused_with_a_registry_error(tmp_path):
    path = tmp_path / "inventaire.csv"
    path.write_bytes("id,statut,remplace_par\nT-1,abrogé,\n".encode("latin-1"))
    with pytest.raises(RegistryError, match="UTF-8"):
        load_registry(path)


def test_inventory_without_any_text_is_refused(tmp_path):
    with pytest.raises(RegistryError, match="aucun texte"):
        load_registry(_write_inventory(tmp_path))


# Numéros de ligne
def test_line_number_is_right_after_a_multiline_quoted_field_with_commas(tmp_path):
    path = tmp_path / "inventaire.csv"
    path.write_text(
        "id,statut,remplace_par,remarques_structure\n"
        'T-1,en vigueur,,"premier, avec\nvirgules, sur\ntrois lignes"\n'
        "T-2,abrogee,,ok\n"
        "T-3,en vigueur,,ok\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryError, match=r"ligne 5, champ « statut »"):
        load_registry(path)


def test_blank_line_in_the_middle_does_not_shift_the_line_number(tmp_path):
    path = tmp_path / "inventaire.csv"
    path.write_text("id,statut,remplace_par\nT-1,en vigueur,\n\nT-2,abrogee,\n", encoding="utf-8")
    with pytest.raises(RegistryError, match=r"ligne 4, champ « statut »"):
        load_registry(path)


# Unicode
def test_decomposed_unicode_status_is_accepted_and_the_faulty_value_is_shown_with_repr(tmp_path):
    decomposed = "abrogé"  # « abrogé » en lettre + accent combinant
    registry = load_registry(_write_inventory(tmp_path, f"T-1,{decomposed},"))
    assert registry["T-1"]["statut"] == "abrogé"
    with pytest.raises(RegistryError, match=r"'abrogee'"):
        load_registry(_write_inventory(tmp_path, "T-1,abrogee,"))
