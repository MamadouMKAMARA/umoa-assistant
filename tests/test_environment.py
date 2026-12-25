"""Vérifie que l'environnement de la phase 1 est en place (D-012).

Ces tests échouent avec un message clair si un outil manque, avant que le pipeline
n'échoue de façon moins lisible.
"""
import shutil
import subprocess

import pytest


def test_python_packages_are_importable():
    import numpy  # noqa: F401
    import ollama  # noqa: F401
    import pymupdf  # noqa: F401
    import yaml  # noqa: F401


def test_src_is_importable():
    import src  # noqa: F401


def test_tesseract_has_french_model():
    tesseract = shutil.which("tesseract")
    if not tesseract:  # CI ou clone sans l'outil : sauté et compté, pas en échec
        pytest.skip("Tesseract n'est pas installé (brew install tesseract)")
    result = subprocess.run([tesseract, "--list-langs"], capture_output=True, text=True)
    langs = (result.stdout + result.stderr).split()
    assert "fra" in langs, "Le modèle français fra.traineddata manque dans tessdata"


@pytest.mark.ollama
def test_ollama_serves_the_phase1_models():
    import ollama

    try:
        names = {m.model for m in ollama.list().models}
    except Exception as exc:  # serveur arrêté
        pytest.skip(f"Ollama ne répond pas : {exc}")
    for model in ("bge-m3:latest", "qwen2.5:3b"):
        assert model in names, f"Modèle {model} absent : ollama pull {model.split(':')[0]}"
