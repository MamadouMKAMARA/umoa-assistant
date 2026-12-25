"""Tests du contrôle des fichiers versionnés et des messages de commit (ticket 02, phase 3)."""
import subprocess

import pytest

from scripts import check_repo


def test_versioned_pdf_is_refused():
    problems = check_repo.forbidden_files(["README.md", "corpus/raw/LBC-01.pdf"])

    assert problems == ["corpus/raw/LBC-01.pdf"]


def test_versioned_index_and_generated_files_are_refused_but_gitkeep_and_metrics_are_allowed():
    paths = [
        "indexes/bge-m3/vectors.npy",
        "indexes/bge-m3/chunks.jsonl",
        "corpus/processed/LBC-01/pages.jsonl",
        "corpus/processed/.gitkeep",
        "experiments/reponse/per_question.csv",
        "experiments/reponse/traces.jsonl",
        "experiments/reponse/metrics.json",
        "models/bge/model.safetensors",
        "src/retrieval/index.py",
    ]

    problems = check_repo.forbidden_files(paths)

    assert problems == [
        "indexes/bge-m3/vectors.npy",
        "indexes/bge-m3/chunks.jsonl",
        "corpus/processed/LBC-01/pages.jsonl",
        "experiments/reponse/per_question.csv",
        "experiments/reponse/traces.jsonl",
        "models/bge/model.safetensors",
    ]


def test_ai_cosignature_in_commit_message_is_refused():
    clean = "Ajout de la commande check\n\nExplication du choix."
    assert check_repo.has_ai_signature(clean) is False
    for message in (
        "Fix\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
        "Fix\n\nco-authored-by: Claude Opus 4 <noreply@anthropic.com>",
        "Fix\n\nCo-authored-by: Copilot <copilot@github.com>",
        "Fix\n\nGenerated with Claude Code",
        "Fix\n\n🤖 Generated with [Claude Code](https://claude.com/claude-code)",
        "Fix\n\nSigned-off-by: Bot <noreply@anthropic.com>",
    ):
        assert check_repo.has_ai_signature(message) is True, message


def test_commit_message_merely_mentioning_claude_code_is_accepted():
    assert check_repo.has_ai_signature("Hooks : blocage des attributions à Claude Code") is False


def make_repo(tmp_path, commits):
    """Dépôt git jetable : `commits` est une liste de (message, {chemin: contenu})."""
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=T", "-c", "user.email=t@example.org", "-C", str(tmp_path), *args],
            check=True, capture_output=True,
        )
    tmp_path.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    for message, files in commits:
        for name, content in files.items():
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        git("add", "-A")
        git("commit", "-q", "--allow-empty-message", "-m", message)
    return tmp_path


def test_repo_check_fails_on_versioned_pdf_and_on_ai_cosignature_and_passes_on_clean_repo(
    tmp_path, capsys
):
    clean = make_repo(tmp_path / "clean", [("Ajout du README", {"README.md": "x"})])
    assert check_repo.main(["--repo", str(clean)]) == 0

    pdf = make_repo(tmp_path / "pdf", [("Ajout d'un texte", {"corpus/raw/LBC-01.pdf": "x"})])
    assert check_repo.main(["--repo", str(pdf)]) == 1
    assert "corpus/raw/LBC-01.pdf" in capsys.readouterr().out

    signed = make_repo(
        tmp_path / "signed",
        [("Ajout\n\nCo-Authored-By: Claude <noreply@anthropic.com>", {"README.md": "x"})],
    )
    assert check_repo.main(["--repo", str(signed)]) == 1
    assert "co-signature" in capsys.readouterr().out


def test_repo_check_reads_only_commits_after_the_base(tmp_path):
    repo = make_repo(tmp_path, [
        ("Ancien\n\nCo-Authored-By: Claude <noreply@anthropic.com>", {"a.txt": "1"}),
        ("Récent", {"b.txt": "2"}),
    ])
    first = subprocess.run(
        ["git", "-C", str(repo), "rev-list", "--max-parents=0", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()

    assert check_repo.main(["--repo", str(repo), "--base", first]) == 0


def root_of(repo):
    return subprocess.run(
        ["git", "-C", str(repo), "rev-list", "--max-parents=0", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


SIGNED = "Milieu\n\nCo-Authored-By: Claude <noreply@anthropic.com>"


def test_signed_commit_in_the_middle_of_the_range_is_caught_and_signed_root_excluded_by_base(
    tmp_path,
):
    repo = make_repo(tmp_path, [
        ("Racine", {"a.txt": "1"}),
        (SIGNED, {"b.txt": "2"}),
        ("Dernier", {"c.txt": "3"}),
    ])
    assert check_repo.main(["--repo", str(repo), "--base", root_of(repo)]) == 1

    signed_root = make_repo(tmp_path / "r2", [
        ("Racine\n\nCo-Authored-By: Claude <noreply@anthropic.com>", {"a.txt": "1"}),
        ("Suite", {"b.txt": "2"}),
        ("Fin", {"c.txt": "3"}),
    ])
    assert check_repo.main(["--repo", str(signed_root), "--base", root_of(signed_root)]) == 0


def test_pdf_added_then_removed_inside_the_range_is_still_refused(tmp_path, capsys):
    repo = make_repo(tmp_path, [("Racine", {"a.txt": "1"}), ("Ajout", {"corpus/raw/x.pdf": "p"})])
    subprocess.run(["git", "-C", str(repo), "rm", "-q", "corpus/raw/x.pdf"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@example.org",
         "commit", "-q", "-m", "Retrait"],
        check=True,
    )

    assert check_repo.main(["--repo", str(repo), "--base", root_of(repo)]) == 1
    assert "corpus/raw/x.pdf" in capsys.readouterr().out


@pytest.mark.parametrize("message", [
    "Fix\n\nGénéré avec Claude Code",
    "Fix\n\nGenere avec [Claude Code](https://claude.com/claude-code)",
    "Fix\n\nCo-Authored-By Claude",
    "Fix\n\nCo-authored by: Someone",
    "Fix\n\nAssisted-by: Claude Opus",
    "Fix\n\nvoir https://claude.ai/code",
    "Fix\n\nGenerated by Claude",
    "Fix\n\nGenerated with [Claude Code]",
])
def test_each_ai_signature_form_is_refused(message):
    assert check_repo.has_ai_signature(message) is True


def test_message_mentioning_generated_index_and_claude_md_is_accepted():
    assert check_repo.has_ai_signature("Index generated with bge-m3 ; CLAUDE.md hors dépôt") is False


def test_without_base_the_whole_history_is_checked_and_empty_message_does_not_crash(tmp_path):
    repo = make_repo(tmp_path, [
        ("Ancien\n\nCo-Authored-By: Claude <noreply@anthropic.com>", {"a.txt": "1"}),
        ("", {"b.txt": "2"}),
        ("Dernier", {"c.txt": "3"}),
    ])

    assert check_repo.main(["--repo", str(repo)]) == 1
    assert check_repo.main(["--repo", str(repo), "--base", "0" * 40]) == 1


def test_unknown_base_gives_a_clear_message_without_traceback(tmp_path, capsys):
    repo = make_repo(tmp_path, [("Racine", {"a.txt": "1"})])

    code = check_repo.main(["--repo", str(repo), "--base", "deadbeef" * 5])

    out = capsys.readouterr().out
    assert code == 1
    assert "base inconnue" in out
    assert "Traceback" not in out


def test_env_files_model_weights_and_nested_generated_dirs_are_refused():
    paths = [
        ".env", ".env.local", "sub/.env",
        "weights/model.pt", "weights/m.bin", "m.gguf", "m.onnx", "m.pkl",
        "work/indexes/v.txt", "work/cache/c.txt", "work/traces/t.txt", "work/models/m.txt",
        "docs/environment.md", "src/retrieval/index.py", "corpus/raw/.gitkeep",
    ]

    assert check_repo.forbidden_files(paths) == paths[:-3]
