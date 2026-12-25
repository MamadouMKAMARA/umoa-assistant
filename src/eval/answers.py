"""Run de réponse sur le jeu de test : refus par seuil, citations valides (ticket 10).

`python -m src.eval.answers <RUN_ID> --hypothesis "…" [--threshold X | --calibrate]` :
pour chaque question de `eval/questions.csv`, recherche sur l'index de référence puis
`answer()` ; écrit `experiments/<RUN_ID>/` (config.yaml, metrics.json, per_question.csv,
traces.jsonl). Une question « à refuser » est une question sans `attendus`.
Les citations exactes, l'abrogé non signalé et les réponses mixtes sont décrits dans
`citation_checks` (D-049).
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import re
import time
import unicodedata
from pathlib import Path

import yaml

from src.eval.metrics import Pair
from src.eval.questions import SETS, load_questions, parse_expected
from src.eval.run import ROOT, duration_summary, latency_by_stage, sha256_file
from src.generation.answer import (
    ABSTENTION,
    DEFAULT_OUTPUT_FORMAT,
    LLM_OPTIONS,
    OUTPUT_FORMATS,
    REFERENCE_INDEX_DIR,
    answer_with_trace,
    best_score,
    count_markers,
    default_search,
    index_versions,
    instruction_for,
    ollama_llm,
    require_llm_model,
)
from src.generation import answer as answer_module
from src.registry import load_registry_or_exit
from src.retrieval.index import canonical_model
from src.retrieval.pipeline import Pipeline
from src.trace import git_state, machine_fingerprint

K = 5  # passages donnés au LLM, comme la ligne de commande de réponse
ROW_COLUMNS = [
    "id", "type_question", "a_refuser", "refus", "motif", "marqueurs", "marqueurs_valides",
    "sources_citees", "sources_exactes", "abroge_non_signale", "reponse_mixte",
]  # fmt: skip
# `unit_id` d'un article ou d'une de ses définitions ; annexes et préambule n'ont pas d'article.
ARTICLE_UNIT = re.compile(r"([^:]+):art-(\d+)(?::def-\d+)?")
RULE = "refus si le meilleur score de la dernière étape est strictement sous le seuil"
CALIBRATION_RULE = (
    " ; seuil = plus petit meilleur score des questions qui ont une réponse, moins 0,01,"
    " arrondi vers le bas au centième"
)


def calibrate_threshold(best_scores: list[float]) -> float:
    """Seuil de refus : plus petit meilleur score des questions qui ont une réponse, moins 0,01.

    Arrondi vers le bas au centième ; l'arrondi à 6 décimales avant le plancher absorbe
    les erreurs de flottant (0,29 * 100 = 28,999999999999996).
    """
    scores = [x for x in best_scores if not math.isnan(x)]  # un NaN fausserait min
    if not scores:
        raise ValueError("aucun score : le seuil ne peut pas être calculé")
    return math.floor(round(min(scores) * 100 - 1, 6)) / 100


class _MemoPipeline:
    """Un pipeline qui garde le résultat de chaque question : le calibrage et la réponse partagent une recherche."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.found: dict[str, dict] = {}

    def run(self, question: str, k: int) -> dict:
        if question not in self.found:
            self.found[question] = self.pipeline.run(question, k)
        return self.found[question]


def _yes_no(flag: bool) -> str:
    return "oui" if flag else "non"


def _fold(text: str) -> str:
    """Texte sans casse, sans accents, à espaces simples : pour y chercher une formule."""
    letters = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in letters if not unicodedata.combining(c)).split())


def citation_checks(envelope: dict, expected: set[Pair]) -> dict:
    """Contrôles des citations d'une enveloppe (D-049).

    `sources_citees` : sources de la réponse ; `sources_exactes` : celles dont le texte et
    l'article (lus dans `unit_id`) font partie des `expected`. `abroge_non_signale` : une
    source est « abrogé » et le texte de la réponse ne contient pas « abrog ». `reponse_mixte` :
    la réponse gardée contient l'abstention « je ne sais pas ». Un refus n'a ni texte ni source :
    il ne compte pour rien.
    """
    exact = 0
    for source in envelope["sources"]:
        unit = ARTICLE_UNIT.fullmatch(source["unit_id"])
        exact += bool(unit) and (unit[1], int(unit[2])) in expected
    text = _fold(envelope["texte"])
    repealed = any(source["statut"] == "abrogé" for source in envelope["sources"])
    return {
        "sources_citees": len(envelope["sources"]), "sources_exactes": exact,
        "abroge_non_signale": repealed and "abrog" not in text,
        "reponse_mixte": ABSTENTION in text,
    }


def _count_by_reason(refused: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in refused:
        reason = r["motif"].split(" : ")[0]  # « JSON invalide : <détail> » : une seule cause
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def _metrics(records: list[dict]) -> dict:
    """La section `reponse` de metrics.json, calculée sur les enregistrements des questions."""
    refused = [r for r in records if r["refus"]]
    emitted = sum(r["marqueurs"] for r in records)
    valid = sum(r["marqueurs_valides"] for r in records)
    by_reason = _count_by_reason(refused)
    durations = [r["generation_ms"] for r in records if r["generation_ms"] is not None]
    # La part ne porte que sur les questions qui ont des attendus : les deux comptes aussi.
    cited = sum(r["sources_citees"] for r in records if not r["a_refuser"])
    exact = sum(r["sources_exactes"] for r in records if not r["a_refuser"])
    return {
        "n_questions": len(records),
        "a_refuser": sum(r["a_refuser"] for r in records),
        "refus_corrects": sum(r["a_refuser"] for r in refused),
        "refus_a_tort": sum(not r["a_refuser"] for r in refused),
        "reponses_a_tort": sum(r["a_refuser"] for r in records if not r["refus"]),
        "refus_par_motif": by_reason,
        "refus_corrects_par_motif": _count_by_reason([r for r in refused if r["a_refuser"]]),
        "marqueurs_emis": emitted,
        "marqueurs_valides": valid,
        "part_citations_valides": valid / emitted if emitted else None,
        "generation_ms": duration_summary(durations) if durations else None,
        "sources_citees": cited,
        "sources_exactes": exact,
        "part_citations_exactes": exact / cited if cited else None,
        "abroge_non_signale": sum(r["abroge_non_signale"] for r in records),
        "reponses_mixtes": sum(r["reponse_mixte"] for r in records if not r["a_refuser"]),
    }


def _record(row: dict, trace: dict, candidates: list[dict], output_format: str) -> dict:
    """L'enregistrement d'une question, lu dans sa trace : sert au run et au rejeu."""
    output = trace["sortie_llm"]
    emitted, valid = count_markers(output, candidates, output_format) if output else (0, 0)
    generation = [s["duration_ms"] for s in trace["stages"] if s["name"] == "generation"]
    return {
        "id": row["id"], "type_question": row["type_question"],
        "a_refuser": not row["attendus"], "refus": trace["refus"]["oui"],
        "motif": trace["refus"]["motif"], "marqueurs": emitted,
        "marqueurs_valides": valid, "generation_ms": generation[0] if generation else None,
        **citation_checks(trace["enveloppe"], parse_expected(row["attendus"])),
    }  # fmt: skip


def metrics_from_traces(
    traces: list[dict], questions: list[dict], output_format: str = DEFAULT_OUTPUT_FORMAT
) -> dict:
    """La section `reponse` recalculée depuis les traces d'un run, sans recherche ni LLM.

    Le refus et la sortie sont ceux que la trace a enregistrés : rien n'est revérifié. La
    trace ne dit pas quels passages sont citables : seul le préambule ne l'est pas (D-015).
    `output_format` n'y est pas non plus. `questions` : les lignes du jeu, jointes par `id`.
    """
    by_id = {row["id"]: row for row in questions}
    records = []
    for trace in traces:
        searches = [s["candidates"] for s in trace["stages"] if "candidates" in s]
        candidates = [
            {**c, "citable": not c["unit_id"].endswith(":preambule")} for c in searches[-1][:K]
        ]
        records.append(_record(by_id[trace["id"]], trace, candidates, output_format))
    return _metrics(records)


def main(
    argv: list[str] | None = None, search=None, llm=None, inventory=None, questions=None,
    clock=time.perf_counter, git=None, machine=None, list_models=None,
) -> None:  # fmt: skip
    """Lance le run de réponse et écrit `experiments/<RUN_ID>/`.

    `search`, `llm`, `inventory`, `questions` (chemin), `clock` et `git` (commit, dirty) sont
    injectables (tests) ; par défaut : l'index de référence, le modèle `--model` (`qwen2.5:3b`), `corpus/inventaire.csv`,
    `eval/questions.csv`. `machine` (empreinte injectable) vaut par défaut `machine_fingerprint()`. Sans `--threshold` ni `--calibrate`, le seuil est `REFUSAL_THRESHOLD`.
    Lève FileExistsError si le dossier du run existe (D-010), avant toute recherche. Sans `llm`
    injecté, un modèle absent d'Ollama (ou un serveur muet) quitte avec le code 2, avant toute
    recherche et sans créer de dossier ; `list_models` (modèles installés) est injectable.
    """
    parser = argparse.ArgumentParser(description="Run de réponse : refus par seuil et citations.")
    parser.add_argument("run_id")
    parser.add_argument("--hypothesis", default=None, help="obligatoire (règle 8)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--threshold", type=float, default=None, help="seuil de refus")
    mode.add_argument("--calibrate", action="store_true",
                      help="seuil calculé sur les meilleurs scores des questions qui ont une réponse")  # fmt: skip
    parser.add_argument("--format", dest="output_format", choices=OUTPUT_FORMATS,
                        default=DEFAULT_OUTPUT_FORMAT, help="format de sortie du LLM")  # fmt: skip
    parser.add_argument("--model", type=canonical_model, default=answer_module.LLM_MODEL, help="modèle de réponse (Ollama)")
    parser.add_argument("--experiments-dir", default=ROOT / "experiments")
    parser.add_argument("--jeu", choices=SETS, default=None,
                        help="ne garde que les questions de ce jeu (comme src.eval.run)")  # fmt: skip
    args = parser.parse_args(argv)
    if not args.hypothesis:
        parser.error("--hypothesis est obligatoire (règle 8 : prédire avant de mesurer)")
    run_dir = Path(args.experiments_dir) / args.run_id
    if run_dir.exists():
        raise FileExistsError(f"le run {args.run_id} existe déjà : un run ne se modifie pas (D-010)")
    if llm is None:
        require_llm_model(args.model, list_models)
    questions_path = Path(questions or ROOT / "eval" / "questions.csv")
    rows = load_questions(questions_path)
    if args.jeu:
        rows = [r for r in rows if r["jeu"] == args.jeu]
        if not rows:
            raise SystemExit(f"aucune question dans le jeu {args.jeu!r}")
    for row in rows:  # une cellule mal formée arrête ici, pas au milieu d'un long run
        parse_expected(row["attendus"])
    registry = load_registry_or_exit(inventory or ROOT / "corpus" / "inventaire.csv")
    uses_reference_index = search is None
    search = search or default_search(text_ids=sorted(registry.ids()))
    llm = llm or ollama_llm(args.model, output_format=args.output_format)
    pipeline = _MemoPipeline(Pipeline({"dense": search}, k=K))  # une recherche par question
    index_info = index_versions(REFERENCE_INDEX_DIR if uses_reference_index else None)
    threshold = args.threshold if args.threshold is not None else answer_module.REFUSAL_THRESHOLD
    if args.calibrate:
        best = [best_score(pipeline.run(r["question"], K)["candidates"]) for r in rows if r["attendus"]]
        threshold = calibrate_threshold([b for b in best if b is not None])
    if threshold is None:
        refusal = {"threshold": None, "rule": "aucun seuil"}
    else:
        rule = RULE + (CALIBRATION_RULE if args.calibrate else "")
        refusal = {"threshold": threshold, "provisoire": True, "rule": rule}
    records, traces = [], []
    stage_lists = []
    for row in rows:
        trace, candidates = answer_with_trace(
            row["question"], pipeline, llm, registry, threshold=threshold,
            index_info=index_info, git=git, clock=clock, output_format=args.output_format,
        )  # fmt: skip
        records.append(_record(row, trace, candidates, args.output_format))
        traces.append({"id": row["id"], **trace})
        stage_lists.append(trace["stages"])
    commit, dirty = git or git_state(ROOT)
    config = {
        "run_id": args.run_id, "date": datetime.date.today().isoformat(),
        "hypothesis": args.hypothesis, "git_commit": commit, "git_dirty": dirty,
        "questions": "eval/questions.csv", "questions_sha": sha256_file(questions_path),
        "inventory_sha": registry.sha256, **index_info,
        "pipeline": {"retrievers": ["dense"], "fusion": "none", "reranker": "none"},
        "llm_model": getattr(llm, "model_name", None), "llm_options": dict(LLM_OPTIONS),
        "output_format": args.output_format,
        "prompt_sha": hashlib.sha256(instruction_for(args.output_format).encode("utf-8")).hexdigest(),
        "index": REFERENCE_INDEX_DIR.name, "k": K, "refusal": refusal,
    }  # fmt: skip
    if args.jeu:  # absent sans l'option : les runs existants gardent leur config
        config["jeu"] = args.jeu
    metrics = {
        "reponse": _metrics(records), "latency_ms": latency_by_stage(stage_lists),
        "machine": machine or machine_fingerprint(),
    }
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with open(run_dir / "per_question.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "id": r["id"], "type_question": r["type_question"],
                    "a_refuser": _yes_no(r["a_refuser"]), "refus": _yes_no(r["refus"]),
                    "motif": r["motif"] or "", "marqueurs": r["marqueurs"],
                    "marqueurs_valides": r["marqueurs_valides"],
                    "sources_citees": r["sources_citees"], "sources_exactes": r["sources_exactes"],
                    "abroge_non_signale": _yes_no(r["abroge_non_signale"]),
                    "reponse_mixte": _yes_no(r["reponse_mixte"]),
                }
            )  # fmt: skip
    with open(run_dir / "traces.jsonl", "w", encoding="utf-8") as f:
        for trace in traces:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
