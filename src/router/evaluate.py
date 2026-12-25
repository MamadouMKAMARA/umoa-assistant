"""Mesure du routeur, en une commande : matrice module attendu / module choisi et erreurs.

Usage : `python -m src.router.evaluate [--questions FICHIER] [--lot LOT]`

Colonnes lues : `id, question, module_attendu, parties_attendues, lot` ; les autres sont ignorées.
`parties_attendues` : « chiffres=… | textes=… », vide pour ne pas comparer les parties.
"""
import argparse
import csv
import re
from pathlib import Path

from src.retrieval.index import ROOT
from src.router.route import route
from src.stats.download import STATS_DIR
from src.stats.match import plain

QUESTIONS = ROOT / "eval" / "questions_routage.csv"
MODULES = ("textes", "chiffres", "mixte", "aucun")
LABEL = re.compile(r"\b(textes|chiffres)\s*[=:]", re.IGNORECASE)


def expected_parts(cell: str) -> dict[str, str]:
    """« chiffres=… | textes=… » -> texte sans ponctuation de chaque partie."""
    pieces = LABEL.split(cell)[1:]
    return {name.lower(): plain(part) for name, part in zip(pieces[::2], pieces[1::2])}


def _comparable(part: str | None) -> str:
    return re.sub(r"^et ", "", plain(part or ""))


def evaluate(rows: list[dict], stats_dir=STATS_DIR) -> tuple[dict, list[str]]:
    """(matrice attendu -> choisi -> nombre, lignes d'erreur)."""
    matrix = {expected: dict.fromkeys(MODULES, 0) for expected in MODULES}
    errors = []
    for row in rows:
        expected, chosen = row["module_attendu"].strip(), route(row["question"], stats_dir)
        matrix[expected][chosen.modules] += 1
        if chosen.modules != expected:
            errors.append(f"{row['id']} : attendu {expected}, choisi {chosen.modules} : {row['question']}")
            continue
        wanted = expected_parts(row.get("parties_attendues") or "")
        got = {name: _comparable(part) for name, part in chosen.parties.items()}
        if wanted and {name: _comparable(part) for name, part in wanted.items()} != got:
            shown = " | ".join(f"{name}={part or '(non isolée)'}" for name, part in chosen.parties.items())
            errors.append(f"{row['id']} : parties différentes, choisies : {shown}")
    return matrix, errors


def main(argv=None, stats_dir=STATS_DIR) -> None:
    parser = argparse.ArgumentParser(description="Matrice du routeur sur un fichier de questions.")
    parser.add_argument("--questions", type=Path, default=QUESTIONS, help="fichier CSV des questions")
    parser.add_argument("--lot", help="ne garder que ce lot")
    args = parser.parse_args(argv)
    with args.questions.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if not args.lot or row.get("lot") == args.lot]
    if args.lot and not rows:
        parser.error(f"lot inconnu : « {args.lot} » (aucune question dans {args.questions.name})")
    matrix, errors = evaluate(rows, stats_dir)
    print(f"{len(rows)} questions ({args.questions.name}, lot : {args.lot or 'tous'})")
    print("Lignes : module attendu ; colonnes : module choisi.")
    print(f"{'':10}" + "".join(f"{name:>10}" for name in MODULES))
    for expected in MODULES:
        print(f"{expected:10}" + "".join(f"{matrix[expected][name]:>10}" for name in MODULES))
    print(f"\n{len(errors)} erreur(s)")
    print("\n".join(errors))


if __name__ == "__main__":
    main()
