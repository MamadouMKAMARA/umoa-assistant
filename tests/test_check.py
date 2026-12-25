"""Tests de la commande unique de contrôle `scripts/check.py` (ticket 02, phase 3)."""
import subprocess
import sys
from pathlib import Path

from scripts import check

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class FakeRunner:
    """Remplace subprocess : enregistre les commandes, rend des sorties préparées."""

    def __init__(self, outputs):
        self.outputs = outputs  # une (code, sortie) par commande, dans l'ordre
        self.commands = []

    def __call__(self, command):
        self.commands.append(command)
        return self.outputs[len(self.commands) - 1]


def test_check_runs_pinned_linter_then_tests_with_project_python_and_reports_skipped(capsys):
    runner = FakeRunner([
        (0, "All checks passed!\n"),
        (0, "SKIPPED [1] tests/test_run.py:833: corpus/processed absent\n"
            "442 passed, 128 skipped, 11 deselected in 2.95s\n"),
    ])

    code = check.main(runner=runner)

    lint, tests = runner.commands
    assert lint == [sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"]
    assert tests[:3] == [sys.executable, "-m", "pytest"]
    assert "not ollama and not reranker" in tests
    assert "-rs" in tests
    assert code == 0
    assert "128 sautés" in capsys.readouterr().out


def test_tests_needing_tesseract_are_skipped_not_failed_when_tesseract_is_absent(tmp_path):
    # PATH vide : Tesseract est introuvable, comme sur un serveur de CI sans l'outil.
    env = {"PATH": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "tests/test_environment.py",
         "-k", "tesseract"],
        capture_output=True, text=True, env=env, cwd=PROJECT_ROOT,
    )

    assert result.returncode == 0, result.stdout
    assert "1 skipped" in result.stdout
    assert "failed" not in result.stdout


def test_check_explains_how_to_install_ruff_when_the_project_python_lacks_it(capsys):
    runner = FakeRunner([(1, "/venv/bin/python: No module named ruff\n")])

    code = check.main(runner=runner)

    out = capsys.readouterr().out
    assert code == 1
    assert "installer ruff==0.15.2 dans le .venv" in out
    assert ".venv/bin/python -m pip install ruff==0.15.2" in out
    assert "Traceback" not in out


def test_check_returns_1_when_the_linter_fails_even_if_tests_pass():
    runner = FakeRunner([(1, "src/x.py:1:1: F401 unused import\n"), (0, "5 passed in 0.1s\n")])

    assert check.main(runner=runner) == 1


def test_check_counts_skips_from_the_final_summary_line_not_from_skip_reasons(capsys):
    runner = FakeRunner([
        (0, "All checks passed!\n"),
        (0, "SKIPPED [1] tests/a.py:3: 9 skipped earlier in a fixture\n"
            "442 passed, 3 skipped in 2.95s\n"),
    ])

    check.main(runner=runner)

    assert "3 sautés" in capsys.readouterr().out


def test_check_does_not_claim_zero_skips_when_pytest_crashed(capsys):
    runner = FakeRunner([(0, "All checks passed!\n"), (2, "ImportError: boom\n")])

    code = check.main(runner=runner)

    out = capsys.readouterr().out
    assert code == 1
    assert "0 sautés" not in out
    assert "inconnu" in out
