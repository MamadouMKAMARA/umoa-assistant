"""Sonde de diagnostic : `python -m src.probe "question"` (ticket 03 de la phase 3).

Pose une question au même pipeline que la ligne de commande et montre ce que chaque étape
a transmis : candidats et scores, durées, sortie brute du LLM, enveloppe, motif de refus.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from src.generation.answer import (
    DEFAULT_OUTPUT_FORMAT,
    LLM_MODEL,
    OUTPUT_FORMATS,
    REFERENCE_INDEX_DIR,
    REFUSAL_THRESHOLD,
    _versions,
    answer_with_trace,
    default_search,
    index_versions,
    installed_models,
    ollama_llm,
)
from src.eval.questions import parse_expected
from src.registry import load_registry_or_exit
from src.retrieval.index import EMBEDDING_MODEL, ROOT, _same_model, canonical_model
from src.retrieval.pipeline import Pipeline
from src.trace import trace_stage


def _format_stage(stage: dict) -> list[str]:
    lines = [f"== étape {stage['name']} ({stage['duration_ms']:.1f} ms) =="]
    for rank, c in enumerate(stage.get("candidates", []), start=1):
        scores = " ".join(f"{name}={value:.3f}" for name, value in c["scores"].items() if value is not None)
        lines.append(f"{rank:>2}. {c['unit_id']}  {scores}")
    return lines


def check_environment(index_dir, list_models, need_llm=True, llm_model=LLM_MODEL) -> list[str]:
    """Les problèmes de l'environnement, chacun avec la commande qui le règle (liste vide : tout va bien).

    Vérifie la présence de l'index, la réponse du serveur Ollama et les modèles requis. La
    fraîcheur de l'index est contrôlée ensuite par `default_search`.
    """
    problems = []
    if not (Path(index_dir) / "meta.json").exists():
        problems.append(f"index absent ({index_dir}) : lancer `python -m src.retrieval.index build --chunking dispositions --cleaning`.")
    try:
        names = list_models()
    except Exception as error:  # serveur arrêté, bibliothèque absente…
        return problems + [f"Ollama ne répond pas ({error}) : lancer `ollama serve`."]
    required = [EMBEDDING_MODEL] + ([llm_model] if need_llm else [])
    for model in required:
        if not any(_same_model(name, model) for name in names):
            problems.append(f"modèle {model} absent d'Ollama : lancer `ollama pull {model}`.")
    return problems


def _write_trace(path, trace: dict) -> None:
    """Ajoute la trace (une ligne JSON) au fichier, dossier créé au besoin."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")


def _environment_failure(error) -> int:
    """Message sur stderr, sans trace Python, et code 2 (panne de l'environnement, pas échec de la question)."""
    print(f"environnement inutilisable : {error}", file=sys.stderr)
    return 2


EXPECT_FORMATS = "un identifiant de disposition (ex. LBC-01:art-3) ou des couples texte:article (ex. LBC-01:3 ; LBC-01:58)"


def _check_expected(expected, candidates) -> int:
    """0 si l'attendu figure parmi les candidats (ou si rien n'est demandé), sinon 1.

    Une valeur égale au `unit_id` d'un candidat est trouvée. Sinon, si elle se lit comme des couples
    `texte_id:article` séparés par « ; » (format de `eval/questions.csv`), chaque couple doit être
    couvert par un candidat (même logique que les métriques de run) ; le rang affiché est la
    position (numérotée à partir de 1) du premier candidat qui le couvre.
    """
    if not expected:
        return 0
    if expected in [c["unit_id"] for c in candidates]:
        return 0
    try:  # « ; » avec ou sans espaces autour, comme on le tape à la main
        pairs = sorted(parse_expected(" ; ".join(part.strip() for part in expected.split(";"))))
    except ValueError:
        pairs = []
    ranks = {}
    if pairs:  # les articles des candidats ne sont lus que pour le format texte:article
        from src.eval.run import chunk_pairs  # import local : src.eval.run charge l'ingestion (PyMuPDF)

        for rank, c in enumerate(candidates, start=1):
            for pair in chunk_pairs(c):
                ranks.setdefault(pair, rank)
    missing = [pair for pair in pairs if pair not in ranks] if pairs else [expected]
    found = [f"{t}:{n} (rang {ranks[(t, n)]})" for t, n in pairs if (t, n) in ranks]
    if not missing:
        print("attendu trouvé : " + " ; ".join(found))
        return 0
    names = [m if isinstance(m, str) else f"{m[0]}:{m[1]}" for m in missing]
    if found:
        print("trouvé : " + " ; ".join(found), file=sys.stderr)
    print(f"disposition attendue absente des candidats : {' ; '.join(names)}", file=sys.stderr)
    print(f"formats acceptés pour --expect : {EXPECT_FORMATS}", file=sys.stderr)
    return 1


def main(
    argv=None, search=None, llm=None, inventory=None, index_dir=REFERENCE_INDEX_DIR, list_models=None
) -> int:
    """Pose la question et affiche le diagnostic ; rend le code de sortie (0 : succès).

    `search`, `llm`, `inventory`, `index_dir` et `list_models` sont injectables (tests). Sans
    `search` ni `llm`, l'environnement est contrôlé d'abord (code 2 et message si un élément manque).
    """
    parser = argparse.ArgumentParser(description="Diagnostique une question étape par étape.")
    parser.add_argument("question", help="la question, entre guillemets")
    parser.add_argument("--expect", metavar="ATTENDU",
        help="attendu ; échec (code 1) s'il manque. Deux formats : un identifiant de disposition "
        "(LBC-01:art-3) ou des couples texte:article séparés par « ; » (LBC-01:3 ; LBC-01:58), "
        "trouvés si un des passages gardés couvre l'article")
    parser.add_argument("--trace", metavar="FICHIER", help="ajoute la trace (une ligne JSON) à ce fichier")
    parser.add_argument("--no-llm", action="store_true", help="s'arrête après la recherche (trace de recherche seule)")
    parser.add_argument("--k", type=int, default=5, help="nombre de passages gardés (5 comme la ligne de commande)")
    parser.add_argument("--model", type=canonical_model, default=LLM_MODEL, help="modèle de réponse (Ollama)")
    parser.add_argument("--format", dest="output_format", choices=OUTPUT_FORMATS,
                        default=DEFAULT_OUTPUT_FORMAT, help="format de sortie du LLM")  # fmt: skip
    args = parser.parse_args(argv)
    try:
        registry = load_registry_or_exit(inventory or ROOT / "corpus" / "inventaire.csv")
    except (SystemExit, OSError, ValueError, LookupError) as error:
        return _environment_failure(error)
    if search is None or (llm is None and not args.no_llm):
        problems = check_environment(index_dir, list_models or installed_models, not args.no_llm, args.model)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 2
    index_info = index_versions(index_dir) if search is None else None
    try:
        search = search or default_search(index_dir, text_ids=sorted(registry.ids()))
    except (SystemExit, OSError, ValueError, LookupError) as error:  # index périmé ou à moitié construit
        return _environment_failure(error)
    if llm is None and not args.no_llm:
        llm = ollama_llm(args.model, output_format=args.output_format)
    pipeline = Pipeline({"dense": search}, k=args.k)
    if args.no_llm:
        run = pipeline.run(args.question)
        if args.trace:  # trace de recherche seule : ni prompt, ni sortie du LLM, ni enveloppe
            _write_trace(args.trace, {
                "schema_version": 2, "question": args.question,
                "versions": _versions(registry, **(index_info or index_versions(None))),
                "stages": [trace_stage(st) for st in run["stages"]],
                "prompt": None, "sortie_llm": None, "refus": None, "enveloppe": None,
            })  # fmt: skip
        print(f"Question : {args.question}")
        for stage in run["stages"]:
            print("\n".join(_format_stage(stage)))
        return _check_expected(args.expect, run["candidates"])
    # `answer()` demande toujours 5 passages : on impose `--k` en ignorant le `k` qu'elle transmet.
    k_pipeline = SimpleNamespace(run=lambda question, _k=None: pipeline.run(question, args.k))
    trace, candidates = answer_with_trace(
        args.question, k_pipeline, llm, registry, threshold=REFUSAL_THRESHOLD,
        index_info=index_info, output_format=args.output_format,
    )
    if args.trace:  # le journal de la ligne de commande (traces/cli.jsonl) n'est pas touché
        _write_trace(args.trace, trace)
    print(f"Question : {trace['question']}")
    for stage in trace["stages"]:
        print("\n".join(_format_stage(stage)))
    print("== sortie brute du LLM ==")
    print("(LLM non appelé : refus par seuil)" if trace["sortie_llm"] is None else trace["sortie_llm"])
    print("== enveloppe ==")
    print(json.dumps(trace["enveloppe"], ensure_ascii=False, indent=2))
    refusal = trace["refus"]
    print(f"Motif de refus : {refusal['motif'] if refusal['oui'] else 'aucun'}")
    return _check_expected(args.expect, candidates)


if __name__ == "__main__":
    sys.exit(main())
