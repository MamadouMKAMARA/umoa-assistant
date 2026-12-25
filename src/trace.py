"""Éléments communs des traces JSON : évaluation (`src/eval/run.py`) et ligne de commande (D-017, point 5)."""
import os
import platform
import re
import subprocess
import sys

# Les versions que toute trace porte ; `None` quand une version est inconnue.
VERSION_KEYS = (
    "git_commit", "git_dirty", "index_sha", "inventory_sha", "embedding_model",
    "embedding_digest", "prompt_sha", "config_sha",
)  # fmt: skip


def trace_versions(**known) -> dict:
    """Le bloc `versions` : les clés de `VERSION_KEYS` (`None` si absentes) puis les clés en plus."""
    return {**dict.fromkeys(VERSION_KEYS), **known}


def trace_stage(stage: dict) -> dict:
    """Une étape dans la trace : ses candidats (identité, scores, rangs) et sa durée en ms."""
    candidates = []
    for c in stage["candidates"]:
        candidates.append(
            {
                "chunk_id": c["chunk_id"],
                "unit_id": c["unit_id"],
                "texte_id": c["texte_id"],
                "articles": c["articles"],
                "scores": c["scores"],
                "ranks": c["ranks"],
            }
        )
    traced = {"name": stage["name"], "duration_ms": stage["duration_ms"], "candidates": candidates}
    if "truncated" in stage:  # étape reranker : candidats tronqués à la longueur maximale
        traced["truncated"] = stage["truncated"]
    if "source" in stage:  # étape reranker : « model » ou « cache » (ticket 08b)
        traced["source"] = stage["source"]
    return traced


def git_state(repo_dir) -> tuple[str, bool]:
    """(hash court du commit courant, True si le dépôt n'est pas propre).

    `git status --porcelain` liste aussi les fichiers non suivis : un fichier nouveau non
    commité (par exemple un module du pipeline) rend donc le run « dirty », comme une
    modification d'un fichier suivi. `experiments/` est exclu : les résultats d'un run
    précédent du même job ne sont pas du code.
    """
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=repo_dir, capture_output=True, text=True, check=True
        ).stdout.strip()

    status = ("status", "--porcelain", "--", ".", ":(exclude)experiments")
    return git("rev-parse", "--short", "HEAD"), git(*status) != ""


def read_cpu_model() -> str:
    """Modèle de puce : `sysctl -n machdep.cpu.brand_string` sur macOS, sinon `platform.processor()`."""
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                check=True, timeout=5,
            )  # fmt: skip
            return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor()


def read_gpu_model(runner=subprocess.run) -> str | None:
    """Carte graphique NVIDIA lue par `nvidia-smi` ; `None` sans carte (Mac, nœud sans GPU).

    Sur le cluster, le processeur ne distingue pas une P100 d'une 3090 (D-020).
    """
    command = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    try:
        out = runner(command, capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    names = sorted({line.strip() for line in out.stdout.splitlines() if line.strip()})
    return ", ".join(names) or None


def read_memory_gb() -> float | None:
    """Mémoire vive totale en Go (pages × taille de page) ; `None` si le système ne la donne pas."""
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (ValueError, OSError, AttributeError):
        return None


def read_ollama_version(runner=subprocess.run) -> str | None:
    """Version d'Ollama lue dans `ollama --version` ; `None` s'il est absent ou illisible.

    Ollama peut ajouter un avertissement avant la ligne de version : on cherche le numéro.
    """
    try:
        out = runner(["ollama", "--version"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"\d+\.\d+\.\d+\S*", f"{out.stdout}\n{out.stderr}")
    return found.group(0) if found else None


MACHINE_PROBES = {
    "cpu_model": read_cpu_model,
    "gpu": read_gpu_model,
    "memory_gb": read_memory_gb,
    "os": platform.platform,
    "ollama_version": read_ollama_version,
    "python_version": platform.python_version,
}


def machine_fingerprint(probes: dict | None = None) -> dict:
    """Empreinte de la machine du run : puce, carte graphique, mémoire (Go), système, Ollama, Python (D-020).

    Deux durées ne se comparent que sur la même machine. `probes` (injectable, tests) :
    nom -> fonction sans argument ; par défaut, les lectures réelles de `MACHINE_PROBES`.
    """
    return {name: probe() for name, probe in (probes or MACHINE_PROBES).items()}
