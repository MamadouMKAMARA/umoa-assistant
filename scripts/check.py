"""Commande unique de contrôle : linter épinglé, puis tests, avec le Python du projet.

Usage : `.venv/bin/python scripts/check.py` (ou `python scripts/check.py` en CI).
Le linter (ruff) est épinglé par `required-version` dans pyproject.toml : une autre
version fait échouer la commande au lieu de donner un autre verdict.
Les tests lancés écartent ceux qui exigent Ollama ou le vrai cross-encodeur ; ceux
qui demandent le corpus ou un outil absent sont sautés, et leur nombre est affiché.
"""
import re
import subprocess
import sys

TEST_MARKERS = "not ollama and not reranker"


def run_command(command):
    """Lance `command`, affiche sa sortie et rend (code de retour, sortie)."""
    result = subprocess.run(command, capture_output=True, text=True)
    output = result.stdout + result.stderr
    print(output, end="")
    return result.returncode, output


SUMMARY = re.compile(r"\d+ (?:passed|failed|skipped|error).* in [\d.:]+s")
RUFF_MISSING = (
    "ruff est absent du Python du projet : installer ruff==0.15.2 dans le .venv :\n"
    "  .venv/bin/python -m pip install ruff==0.15.2"
)


def skipped_count(pytest_output):
    """Nombre de tests sautés lu dans la dernière ligne de bilan de pytest.

    Rend None si pytest n'a pas écrit de bilan (plantage) : on ne dit pas « 0 sauté ».
    """
    summaries = [line for line in pytest_output.splitlines() if SUMMARY.search(line)]
    if not summaries:
        return None
    match = re.search(r"(\d+) skipped", summaries[-1])
    return int(match.group(1)) if match else 0


def main(runner=run_command):
    # `python -m ruff` : le linter du projet, pas celui du PATH (version épinglée).
    lint_code, lint_output = runner([sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"])
    if "No module named ruff" in lint_output:
        print(RUFF_MISSING)
        return 1
    tests_code, output = runner(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", "-m", TEST_MARKERS]
    )
    skipped = skipped_count(output)
    if skipped is None:
        print("\nTests : nombre de sautés inconnu (pytest n'a pas fini).")
        tests_code = tests_code or 1
    else:
        print(f"\nTests : {skipped} sautés (voir les raisons ci-dessus).")
    return 1 if lint_code or tests_code else 0


if __name__ == "__main__":
    sys.exit(main())
