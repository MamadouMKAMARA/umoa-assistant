"""Contrôle mécanique des règles 4 et 12 : fichiers versionnés et messages de commit.

Règle 4 : aucun PDF, index ni fichier généré dans git.
Règle 12 : aucune co-signature d'IA dans un message de commit.
"""
import argparse
import re
import subprocess
import sys


# Mêmes interdits que .gitignore (dossiers à toute profondeur, sauf `.gitkeep`).
GENERATED_DIRS = {"indexes", "models", "cache", "traces"}
GENERATED_PREFIXES = ("corpus/raw/", "corpus/processed/")
GENERATED_NAMES = ("per_question.csv", "traces.jsonl", ".env")
GENERATED_SUFFIXES = (
    ".pdf", ".npy", ".faiss", ".safetensors", ".pt", ".bin", ".gguf", ".onnx", ".pkl",
)


def forbidden_files(paths):
    """Chemins versionnés qui n'ont rien à faire dans git (PDF, index, modèles, secrets)."""
    refused = []
    for path in paths:
        *folders, name = path.split("/")
        if name == ".gitkeep":
            continue
        if (
            path.startswith(GENERATED_PREFIXES)
            or GENERATED_DIRS.intersection(folders)
            or name in GENERATED_NAMES
            or name.startswith(".env.")
            or path.lower().endswith(GENERATED_SUFFIXES)
        ):
            refused.append(path)
    return refused


# Règle 12 : aucune ligne Co-Authored-By (de qui que ce soit, humain compris, comme la
# règle globale de l'utilisateur), aucune mention « Generated with Claude… » (ou en
# français, accents facultatifs), « Assisted-by: Claude », lien claude.com/claude-code.
AI_SIGNATURE = re.compile(
    r"^\s*co-authored[- ]by"
    r"|g[eé]n[eé]r[eé]\s+avec\s+\[?claude"
    r"|generated\s+(?:with|by)\s+\[?claude"
    r"|assisted-by\s*:.*claude"
    r"|claude\.(?:com|ai)/(?:claude-)?code"
    r"|@anthropic\.com",
    re.IGNORECASE | re.MULTILINE,
)


def has_ai_signature(message):
    """Vrai si le message de commit porte une co-signature ou une signature d'IA."""
    return AI_SIGNATURE.search(message) is not None


def git_output(repo, *args):
    return subprocess.run(
        ["git", "-C", repo, *args], check=True, capture_output=True, text=True
    ).stdout


def has_base(base):
    return bool(base) and set(base) != {"0"}


def log_range(base):
    """Révisions à lire : `base..HEAD`, ou tout l'historique de HEAD sans base."""
    return f"{base}..HEAD" if has_base(base) else "HEAD"


def commit_messages(repo, base):
    """(sha, message) de chaque commit de la plage."""
    out = git_output(repo, "log", "--format=%H%x00%B%x01", log_range(base))
    messages = []
    for entry in out.split("\x01"):
        if entry.strip():
            sha, _, message = entry.strip().partition("\x00")
            messages.append((sha, message))
    return messages


def added_files(repo, base):
    """Fichiers ajoutés dans la plage, même s'ils ont été retirés ensuite."""
    out = git_output(
        repo, "log", "--diff-filter=A", "--name-only", "--format=", log_range(base)
    )
    return [line for line in out.splitlines() if line]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="dépôt à contrôler")
    parser.add_argument("--base", default="", help="contrôler les commits après cette révision (sans base : tout l'historique)")
    args = parser.parse_args(argv)

    if has_base(args.base):
        known = subprocess.run(
            ["git", "-C", args.repo, "rev-parse", "--verify", "--quiet", f"{args.base}^{{commit}}"],
            capture_output=True,
        )
        if known.returncode != 0:
            print(f"base inconnue : {args.base} (historique incomplet ? fetch-depth: 0 en CI)")
            return 1

    paths = git_output(args.repo, "ls-files").splitlines() + added_files(args.repo, args.base)
    problems = [
        f"fichier versionné interdit (règle 4) : {path}"
        for path in dict.fromkeys(forbidden_files(paths))
    ]
    for sha, message in commit_messages(args.repo, args.base):
        if has_ai_signature(message):
            problems.append(f"co-signature d'IA (règle 12) dans le commit {sha[:7]}")
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
