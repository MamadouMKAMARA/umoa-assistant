"""Rejugement des variantes de recherche (tickets 18 et 23, D-039).

`python -m src.eval.rejudge --plan` : affiche les runs et leurs commandes, sans rien lancer.
`python -m src.eval.rejudge --decide REF RUN1 [RUN2 RUN3]` : chaque variante est comparée à la
dernière configuration retenue. Règle proposée, à confirmer : au moins une métrique (recall@5,
recall@10, MRR) gagne de façon démontrée (D-037 et D-043) et aucune ne perd de façon démontrée.
Une baisse sur une question `version` est signalée (garde-fou de D-005), sans décider. Sous 90
questions, le résultat est indicatif.
"""
import argparse
import csv
import sys
from pathlib import Path

import yaml

from src.eval.compare import CONCLUSION_PROVEN, LABELS, compare_runs

MIN_QUESTIONS = 90  # D-052
RULE = ("règle proposée, à confirmer : au moins un gain démontré, aucune perte démontrée "
        "(recall@5, recall@10, MRR)")  # fmt: skip
RUN = ("python -m src.eval.run --dense {run_id}{options} "
       "--index-dir indexes/bge-m3-dispositions-nettoyage --hypothesis \"<prédiction, règle 8>\"")  # fmt: skip
FILTER = " --citable-only"
STEPS = (  # ordre de D-039 ; la première étape est le filtre des non citables
    ("non citables exclus", "rejuge-citables", ""),
    ("reranker par-dessus", "rejuge-reranker", " --rerank --cache"),
    ("recherche hybride", "rejuge-hybride", " --hybrid"),
)


def plan() -> str:
    """La suite des runs de D-039 : texte seul."""
    lines = [
        "Rejugement (D-039). Rien n'est lancé ; chaque commande attend une prédiction (règle 8).",
        "La référence doit porter sur les mêmes questions (configuration actuelle, sans variante).",
    ]
    for number, (label, run_id, options) in enumerate(STEPS, start=1):
        lines.append(f"{number}. {label}")
        if number == 1:
            lines.append(f"   {RUN.format(run_id=run_id, options=FILTER)}")
            continue
        lines += [
            "   si l'étape 1 passe la règle :",
            f"   {RUN.format(run_id=run_id, options=FILTER + options)}",
            "   si l'étape 1 est refusée :",
            f"   {RUN.format(run_id=run_id + '-sans-filtre', options=options)}",
        ]
    lines += [
        "Le reranker et l'hybride ne se cumulent pas (D-018).",
        "Ensuite : python -m src.eval.rejudge --decide experiments/<REF> puis les runs, dans l'ordre.",
    ]
    return "\n".join(lines)


def stop(message: str):
    """Arrêt avec le code 2, message sur la sortie d'erreur."""
    print(message, file=sys.stderr)
    raise SystemExit(2)


def _options(run) -> set[str]:
    """Les variantes présentes dans la config d'un run."""
    path = Path(run) / "config.yaml"
    if not path.exists():
        stop(f"{path} absent : les options du run sont inconnues")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    pipeline = config.get("pipeline") or {}
    present = {
        "citable-only": bool(config.get("citable_only")),
        "rerank": pipeline.get("reranker", "none") != "none",
        "hybrid": "bm25" in pipeline.get("retrievers", []),
    }
    return {name for name, is_there in present.items() if is_there}


def _questions(run) -> dict[str, dict]:
    with open(Path(run) / "per_question.csv", encoding="utf-8", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def _scores(row: dict) -> tuple[float, float, float]:
    rank = row.get("first_hit_rank")
    return (float(row["recall@5"] or 0), float(row["recall@10"] or 0), 1 / int(rank) if rank else 0.0)


def _version_drops(before, after) -> list[str]:
    """Questions `version` dont une des trois mesures baisse."""
    old, new = _questions(before), _questions(after)
    return sorted(
        qid for qid, row in new.items()
        if row.get("type_question") == "version"
        and any(b < a for a, b in zip(_scores(old[qid]), _scores(row)))
    )  # fmt: skip


def decide(reference, runs: list) -> list[dict]:
    """Applique la règle (D-037, D-043) à la suite des variantes."""
    current, refused, results = reference, set(), []
    for run in runs:
        options = _options(run)
        if options & refused:
            stop(f"{Path(run).name} reprend une option déjà refusée : "
                 f"{', '.join(sorted(options & refused))} ; relancer le run sans elle")  # fmt: skip
        comparison = compare_runs(current, run)
        if comparison.get("kind") == "reponse":
            stop(f"{Path(run).name} est un run de réponse : D-039 porte sur la recherche")
        metrics = comparison["metrics"]
        proven = {name: m for name, m in metrics.items() if m["conclusion"] == CONCLUSION_PROVEN}
        gains = [LABELS.get(n, n) for n, m in proven.items() if m["delta"] > 0]
        losses = [LABELS.get(n, n) for n, m in proven.items() if m["delta"] < 0]
        retained = bool(gains) and not losses
        if losses:
            reason = f"perte démontrée sur {', '.join(losses)}"
        elif gains:
            reason = f"différence démontrée (gain) sur {', '.join(gains)}"
        else:
            reason = "pas de différence démontrée"
        results.append({
            "run": Path(run).name, "against": Path(current).name, "retained": retained,
            "reason": reason, "version_drops": _version_drops(current, run),
        })  # fmt: skip
        if retained:
            current = run
        else:
            refused |= options - _options(current)
    return results


def format_decision(reference, results: list[dict]) -> str:
    """Texte lisible ; sous 90 questions, rien n'est dit « retenue »."""
    n = len(_questions(reference))
    indicative = n < MIN_QUESTIONS
    words = ("remplirait la règle", "ne remplirait pas la règle") if indicative else ("retenue", "refusée")
    lines = []
    if indicative:
        lines.append(f"*** {n} questions : indicatif, ne décide rien (D-052) ***")
    lines.append(RULE)
    for r in results:
        verdict = words[0] if r["retained"] else words[1]
        lines.append(f"{r['run']} : {verdict} (contre {r['against']}) : {r['reason']}")
        if r["version_drops"]:
            lines.append(f"  baisse sur les questions version : {', '.join(r['version_drops'])} "
                         "(garde-fou de D-005, à juger à la main)")  # fmt: skip
    if not indicative:
        kept = [r["run"] for r in results if r["retained"]]
        lines.append(f"configuration retenue : {kept[-1] if kept else Path(reference).name}")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Rejugement des variantes (D-039).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="affiche les runs, sans rien lancer")
    mode.add_argument("--decide", nargs="+", metavar="RUN", help="REF puis 1 à 3 variantes")
    args = parser.parse_args(argv)
    if args.plan:
        print(plan())
        return
    reference, *runs = args.decide
    if not 1 <= len(runs) <= len(STEPS):
        parser.error("--decide demande REF puis 1 à 3 variantes")
    print(format_decision(reference, decide(reference, runs)))


if __name__ == "__main__":
    main()
