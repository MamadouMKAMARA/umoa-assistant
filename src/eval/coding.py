"""Codage des échecs (tickets 16 et 23) : feuille d'un échec par ligne.

`python -m src.eval.coding sheet RUN --out FEUILLE.csv [--recherche RUN_RECHERCHE]` : une ligne
par échec d'un run de réponse, à coder à la main. `etape` est la première étape qui perd un
attendu : `recherche` (hors des 10 premiers), `coupe_top5` (dans les 10, hors des 5 passages
donnés), `reponse` (passages donnés, mais un attendu n'est pas cité, ou la réponse dit « je ne
sais pas »), `refus_a_tort`. Une réponse fausse qui cite les bons articles n'est pas détectée :
les réponses sans signal sont listées pour être relues. Le run de réponse ne garde que les 5
passages : `--recherche` (un run de recherche) donne les 10 premiers et sépare `recherche` de
`coupe_top5`.

`python -m src.eval.coding report FEUILLE.csv` : un faux signal se code `pas_un_echec` dans
`type_echec` (hors dénominateurs). Il donne les types d'échec, part du parsing (D-028) et des
renvois (D-040). Sous 90 questions, rien ne se décide (D-052). La taille du run est lue dans
`FEUILLE.csv.meta.json`, écrit avec la feuille.
"""
import argparse
import csv
import json
from pathlib import Path

from src.eval.answers import K, citation_checks
from src.eval.judging import meta_path, read_sheet, read_traces
from src.eval.metrics import Pair
from src.eval.questions import load_questions, parse_expected
from src.eval.run import ROOT

SHEET_COLUMNS = [
    "id", "type_question", "niveau", "origine", "etape", "attendus_manquants", "sortie",
    "etiquette", "type_echec", "cause_parsing", "cause_renvoi",
]  # fmt: skip
MIN_QUESTIONS = 90  # D-052
PARSING_THRESHOLD, CROSS_THRESHOLD = 0.15, 1 / 3  # D-028, D-040
NOT_A_FAILURE = "pas_un_echec"  # valeur de `type_echec` pour un faux signal
CUT_WARNING = ("AVERTISSEMENT : feuille faite sans --recherche, run à 5 passages : « recherche » "
               "comprend aussi les pertes de la coupe au top 5.")  # fmt: skip
DEPTH = 10  # « recherche » : hors des 10 premiers (grille de codage, D-040)


def _pairs(candidates: list[dict]) -> set[Pair]:
    return {(c["texte_id"], a) for c in candidates for a in c["articles"]}


def _text(pairs) -> str:
    return " ; ".join(f"{t}:{a}" for t, a in sorted(pairs))


def failure(trace: dict, expected: set[Pair], found: set[Pair]) -> tuple[str, set[Pair]] | None:
    """(étape, attendus manquants) de la première perte, `None` sans signal d'échec.

    `found` : couples connus des 10 premiers d'un run de recherche (vide sans `--recherche`).
    """
    searches = [s["candidates"] for s in trace["stages"] if "candidates" in s]
    lost = expected - _pairs(searches[-1][:K])
    if lost:
        deep = found.union(*(_pairs(c[:DEPTH]) for c in searches))
        return ("recherche" if lost - deep else "coupe_top5"), lost
    if trace["refus"]["oui"]:
        return ("refus_a_tort", set()) if expected else None
    if not expected:  # à refuser, et pourtant répondue
        return "reponse", set()
    envelope = trace["enveloppe"]
    cited = {p for p in expected if citation_checks(envelope, {p})["sources_exactes"]}
    mixed = citation_checks(envelope, expected)["reponse_mixte"]
    return ("reponse", expected - cited) if mixed or expected - cited else None


def sheet(run_dir, out, search_run=None, questions=None) -> None:
    """Écrit la feuille de codage ; une feuille existante n'est jamais écrasée."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} existe déjà : une feuille n'est jamais écrasée")
    by_id = {q["id"]: q for q in load_questions(questions or ROOT / "eval" / "questions.csv")}
    found = {}
    if search_run:
        with open(Path(search_run) / "per_question.csv", encoding="utf-8", newline="") as f:
            found = {r["id"]: parse_expected(r["trouves@10"]) for r in csv.DictReader(f)}
    traces = read_traces(run_dir)
    rows, silent = [], []
    for trace in traces:
        q = by_id[trace["id"]]
        if search_run and trace["id"] not in found:
            raise SystemExit(f"{trace['id']} absente du run de recherche {search_run}")
        lost = failure(trace, parse_expected(q["attendus"]), found.get(trace["id"], set()))
        if lost is None:
            if not trace["refus"]["oui"]:
                silent.append(trace["id"])
            continue
        step, missing = lost
        rows.append({
            "id": q["id"], "type_question": q["type_question"], "niveau": q.get("niveau", ""),
            "origine": q.get("origine", ""), "etape": step, "attendus_manquants": _text(missing),
            "sortie": trace["sortie_llm"] or trace["refus"]["motif"] or "",
        })  # fmt: skip
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    depth = max(len(s["candidates"]) for t in traces for s in t["stages"] if "candidates" in s)
    meta = {"run": str(run_dir), "n_questions": len(traces),
            "recherche": str(search_run) if search_run else None,
            "coupe_confondue": not search_run and depth <= K}  # fmt: skip
    meta_path(out).write_text(json.dumps(meta) + "\n", encoding="utf-8")
    print(f"{len(rows)} échecs écrits dans {out} (run de {len(traces)} questions)")
    for step in ("recherche", "coupe_top5", "reponse", "refus_a_tort"):
        print(f"  {step} : {sum(r['etape'] == step for r in rows)}")
    print(f"réponses sans signal d'échec, à relire à la main : {', '.join(silent) or '-'}")
    if meta["coupe_confondue"]:
        print(CUT_WARNING)


def _share(rows: list[dict], column: str, threshold: float) -> tuple[str, str]:
    """(« n sur N (p %) », verdict du seuil) ; les lignes non codées donnent une fourchette."""
    values = [r[column].strip().lower() for r in rows]
    wrong = sorted(set(values) - {"oui", "non", ""})
    if wrong:
        raise SystemExit(f"{column} : valeurs attendues oui | non | vide, lu {wrong}")
    n, yes, uncoded = len(values), values.count("oui"), values.count("")
    if not n:
        return "0 sur 0", "indécis"
    low, high = yes / n, (yes + uncoded) / n
    if low >= threshold - 1e-9:
        verdict = "atteint"
    else:
        verdict = "non atteint" if high < threshold - 1e-9 else "indécis"
    if not uncoded:
        return f"{yes} sur {n} ({100 * low:.0f} %)", verdict
    return f"entre {yes} et {yes + uncoded} sur {n} ({100 * low:.0f} % à {100 * high:.0f} %)", verdict


def _uncoded(rows: list[dict], column: str) -> str:
    count = sum(not r[column].strip() for r in rows)
    return f" ; {count} non codée{'s' if count > 1 else ''}" if count else ""


def report(sheet_path) -> str:
    """Le tableau des types d'échec et les deux parts, d'après une feuille codée."""
    every = read_sheet(sheet_path)
    path = meta_path(sheet_path)
    meta = json.loads(path.read_text("utf-8")) if path.exists() else {}
    n_questions = meta.get("n_questions")
    false = [r for r in every if r["type_echec"].strip().lower() == NOT_A_FAILURE]
    rows = [r for r in every if r not in false]
    lines = []
    if n_questions is None or n_questions < MIN_QUESTIONS:
        size = "de taille inconnue" if n_questions is None else f"de {n_questions} questions"
        lines.append(f"*** Run {size} : indicatif, ne décide rien (D-052) ***")
    if meta.get("coupe_confondue"):
        lines.append(CUT_WARNING)
    if false:
        lines.append(f"pas un échec : {len(false)} sur {len(every)} (hors dénominateurs)")
    kinds: dict[str, list[str]] = {}
    for row in rows:
        kinds.setdefault(row["type_echec"].strip() or "non codé", []).append(row["id"])
    lines.append("type d'échec | nombre | exemples | piste")
    lines += [
        f"{kind} | {len(ids)} sur {len(rows)} | {', '.join(ids[:3])} | à compléter"
        for kind, ids in sorted(kinds.items(), key=lambda item: (-len(item[1]), item[0]))
    ]
    share, verdict = _share(rows, "cause_parsing", PARSING_THRESHOLD)
    lines.append(f"parsing : {share}{_uncoded(rows, 'cause_parsing')} ; seuil 15 % (D-028) : {verdict}")
    searches = [r for r in rows if r["etape"] == "recherche"]
    share, verdict = _share(searches, "cause_renvoi", CROSS_THRESHOLD)
    lines.append(
        f"renvois : {share} des échecs de recherche{_uncoded(searches, 'cause_renvoi')} ; "
        f"seuil 1/3 (D-040) : {verdict} (seconde condition, la recherche lexicale, non vérifiée ici)"
    )
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Codage des échecs.")
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("sheet", help="feuille de codage, un échec par ligne")
    s.add_argument("run")
    s.add_argument("--out", required=True)
    s.add_argument("--recherche", help="run de recherche qui donne les 10 premiers")
    s.add_argument("--questions", default=None)
    r = commands.add_parser("report", help="types d'échec et parts, d'après la feuille codée")
    r.add_argument("sheet")
    args = parser.parse_args(argv)
    if args.command == "report":
        print(report(args.sheet))
    else:
        sheet(args.run, args.out, args.recherche, args.questions)


if __name__ == "__main__":
    main()
