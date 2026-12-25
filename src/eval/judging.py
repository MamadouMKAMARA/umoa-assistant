"""Validation du juge (tickets 15 et 23) : feuille à relire, jugement, règle de D-030.

`python -m src.eval.judging sample RUN --out FEUILLE.csv [--n 30] [--seed 0]` : feuille à
relire en aveugle (le verdict du juge n'y figure jamais).
`python -m src.eval.judging judge RUN --model M --out F.jsonl` : juge les réponses du run ;
reprend après une coupure.
`python -m src.eval.judging decide FEUILLE.csv F.jsonl` : accord, κ, confusion et règle de D-030.
Un accord se compte par réponse : « appuyée » si toutes ses affirmations le sont. Les
affirmations sans citation, jamais soumises au juge, sont comptées à part.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import yaml

from src.eval.judge import (
    GRID_VERSION,
    agreement,
    judge_envelope,
    ollama_judge_llm,
    parse_output,
)
from src.generation.answer import require_llm_model
from src.retrieval.index import canonical_model

SHEET_COLUMNS = [
    "id", "type_question", "affirmation_no", "question", "affirmation", "passages",
    "verdict_humain",
]  # fmt: skip


def read_traces(run_dir) -> list[dict]:
    """Les traces d'un run de réponse."""
    with open(Path(run_dir) / "traces.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def trace_passages(trace: dict) -> dict:
    """{unit_id: passage} tel que le LLM l'a reçu : découpé dans le prompt de la trace.

    Le passage n°n du prompt est le n-ième candidat de la dernière étape de recherche.
    """
    body = trace["prompt"].split("\n\nPassages :\n\n", 1)[1].rsplit("\n\nQuestion : ", 1)[0]
    candidates = [s["candidates"] for s in trace["stages"] if "candidates" in s][-1]
    passages = {}
    rest = body.removeprefix("[1] ")
    for n, candidate in enumerate(candidates, start=1):
        parts = re.split(rf"\n\n\[{n + 1}\] (?=\[)", rest, maxsplit=1)
        passages[candidate["unit_id"]] = parts[0].strip()
        if len(parts) == 1:
            break
        rest = parts[1]
    return passages


def run_name(run_dir) -> str:
    """Nom du run : `run_id` de sa config, à défaut le nom du dossier."""
    path = Path(run_dir) / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    return config.get("run_id") or Path(run_dir).resolve().name


def trace_sha(trace: dict) -> str:
    """Empreinte d'une trace : un jugement ne vaut que pour elle."""
    return hashlib.sha256(json.dumps(trace, sort_keys=True).encode("utf-8")).hexdigest()


def meta_path(sheet_path) -> Path:
    """Le fichier qui garde, à côté d'une feuille, ce qu'il faut pour la contrôler."""
    return Path(f"{sheet_path}.meta.json")


def read_sheet(path) -> list[dict]:
    """Une feuille CSV, même réenregistrée par un tableur (BOM, séparateur « ; »)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        return list(csv.DictReader(f, delimiter=";" if header.count(";") > header.count(",") else ","))


def draw(types: dict, n: int, seed: int) -> list[str]:
    """Tire `n` identifiants de `{id: type}`, à tour de rôle entre les types (au moins un chacun)."""
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for qid in sorted(types):
        groups.setdefault(types[qid], []).append(qid)
    if n < len(groups):
        raise SystemExit(f"--n doit valoir au moins {len(groups)} (un par type présent)")
    for ids in groups.values():
        rng.shuffle(ids)
    order = sorted(groups)
    rng.shuffle(order)
    picked = []
    while len(picked) < min(n, len(types)):
        for kind in order:
            if groups[kind] and len(picked) < n:
                picked.append(groups[kind].pop())
    return picked


def sample(run_dir, out, n: int = 30, seed: int = 0) -> None:
    """Écrit la feuille à relire : une ligne par affirmation des réponses tirées."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} existe déjà : une feuille n'est jamais écrasée")
    with open(Path(run_dir) / "per_question.csv", encoding="utf-8", newline="") as f:
        kinds = {r["id"]: r["type_question"] for r in csv.DictReader(f)}
    answered = {
        t["id"]: t for t in read_traces(run_dir)
        if not t["refus"]["oui"] and t["enveloppe"]["affirmations"]
    }  # fmt: skip
    picked = draw({qid: kinds[qid] for qid in answered}, n, seed)
    if len(picked) < n:
        print(f"seulement {len(picked)} réponses non refusées (demandé : {n})")
    lines = []
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for qid in sorted(picked):
            trace = answered[qid]
            passages = trace_passages(trace)
            for number, claim in enumerate(trace["enveloppe"]["affirmations"], start=1):
                writer.writerow({
                    "id": qid, "type_question": kinds[qid], "affirmation_no": number,
                    "question": trace["question"], "affirmation": claim["texte"],
                    "passages": "\n\n".join(f"[{u}] {passages[u]}" for u in claim["citations"]),
                    "verdict_humain": "",
                })  # fmt: skip
                lines.append([qid, number])
    meta = {"run": run_name(run_dir), "lignes": lines,
            "traces": {qid: trace_sha(answered[qid]) for qid in picked}}  # fmt: skip
    meta_path(out).write_text(json.dumps(meta) + "\n", encoding="utf-8")
    print(f"{len(picked)} réponses écrites dans {out}")


GENERATOR_NAMES = ("claude", "anthropic", "opus", "sonnet", "haiku")  # D-047
SIZE = re.compile(r"(?<![a-z\d.])(?:(\d+)x)?(\d+(?:\.\d+)?)([bm])(?![a-z\d])")


def model_size(name: str) -> float | None:
    """Taille en milliards de paramètres lue dans le nom (« 14b », « 8x7b », « 135m »), sinon `None`."""
    found = SIZE.search(name.casefold())
    if not found:
        return None
    count, size, unit = found.groups()
    return int(count or 1) * float(size) / (1000 if unit == "m" else 1)


def check_judge_model(model: str, run_dir) -> None:
    """Refuse un modèle du générateur (D-047), le modèle de réponse (D-034) et un juge dont la
    taille, lisible dans le nom, n'est pas plus grande que celle du modèle de réponse (D-030)."""
    config = yaml.safe_load((Path(run_dir) / "config.yaml").read_text(encoding="utf-8"))
    answering = config["llm_model"]
    if any(word in model.casefold() for word in GENERATOR_NAMES):
        raise SystemExit(f"juge refusé : {model} est un modèle Claude (D-047)")
    if canonical_model(model.casefold()) == canonical_model(answering.casefold()):
        raise SystemExit(f"juge refusé : {model} est le modèle de réponse du run (D-034)")
    size, answer_size = model_size(model), model_size(answering)
    if size is None or answer_size is None:
        print(f"taille illisible dans {model} ou {answering} : vérifier que le juge est plus gros")
    elif size <= answer_size:
        raise SystemExit(f"juge refusé : {model} n'est pas plus gros que {answering} (D-030)")


def _key(line: dict) -> tuple:
    """Ce qui rend un jugement réutilisable : run, réponse, modèle, grille et empreinte de la trace."""
    return (line.get("run"), line["id"], line["modele"]["nom"], line["modele"]["version"],
            line["grille"], line["trace_sha"])  # fmt: skip


def read_judgements(path) -> list[dict]:
    """Les lignes lisibles du fichier de jugements ; une ligne coupée en route est écartée."""
    path = Path(path)
    lines = []
    # Découpe sur \n seulement (U+2028 peut figurer dans un texte), octet par octet.
    for raw in path.read_bytes().split(b"\n") if path.exists() else []:
        if not raw.strip():
            continue
        try:
            lines.append(json.loads(raw.decode("utf-8")))
        except ValueError:
            print("ligne illisible (coupure) : la réponse sera rejugée")
    return lines


def judge(run_dir, model: str, out, llm=None) -> None:
    """Juge les réponses non refusées du run ; chaque jugement est écrit dès qu'il est fini."""
    check_judge_model(model, run_dir)
    if llm is None:
        require_llm_model(model)
        llm = ollama_judge_llm(model)
    out = Path(out)
    name = run_name(run_dir)
    done = {_key(line) for line in read_judgements(out)}
    cut = out.exists() and not out.read_bytes().endswith(b"\n") and out.stat().st_size > 0
    with open(out, "a", encoding="utf-8") as f:
        if cut:
            f.write("\n")
        for trace in read_traces(run_dir):
            if trace["refus"]["oui"] or not trace["enveloppe"]["affirmations"]:
                continue
            sha = trace_sha(trace)
            key = (name, trace["id"], getattr(llm, "model_name", None),
                   getattr(llm, "model_version", None), GRID_VERSION, sha)  # fmt: skip
            if key in done:
                continue
            result = judge_envelope(
                trace["question"], trace["enveloppe"], trace_passages(trace), llm
            )
            line = {"run": name, "id": trace["id"], "trace_sha": sha, **result}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{trace['id']} jugée")


MIN_ANSWERS, MIN_AGREEMENT, MIN_KAPPA = 30, 0.80, 0.6  # D-030
SUPPORTED, UNSUPPORTED = "appuyée", "non appuyée"


def stop(message: str):
    """Arrêt avec le code 2, message sur la sortie d'erreur."""
    print(message, file=sys.stderr)
    raise SystemExit(2)


def _human(row: dict) -> str:
    """Le verdict écrit à la main."""
    cell = row["verdict_humain"].strip()
    verdict, _ = parse_output(f"VERDICT : {cell}")
    if verdict == "hors format":
        raise SystemExit(f"{row['id']} : verdict_humain illisible {cell!r} (appuyée | non appuyée)")
    return verdict


def _labels(rows: list[dict], line: dict | None) -> tuple[str, str] | None:
    """(verdict humain, verdict du juge) d'une réponse, sur les affirmations soumises au juge.

    Une affirmation sans citation est classée sans appel au juge : elle ne compte ni d'un côté
    ni de l'autre. `None` si la réponse n'en a aucune autre.
    """
    verdicts = line["verdicts"] if line else []
    matched = [v["texte"] for v in verdicts] == [r["affirmation"] for r in rows]
    if matched:
        kept = [(r, v) for r, v in zip(rows, verdicts) if v["verdict"] != "sans citation"]
        if not kept:
            return None
        rows, verdicts = [r for r, _ in kept], [v for _, v in kept]
    human = SUPPORTED if all(_human(r) == SUPPORTED for r in rows) else UNSUPPORTED
    if not matched:
        return human, "non jugée"
    found = [v["verdict"] for v in verdicts]
    if "hors format" in found:
        return human, "hors format"
    return human, SUPPORTED if all(v == SUPPORTED for v in found) else UNSUPPORTED


def decide(sheet, judgements) -> dict:
    """Accord entre la feuille relue et le juge, puis la règle de D-030."""
    answers: dict[str, list[dict]] = {}
    for row in read_sheet(sheet):
        answers.setdefault(row["id"], []).append(row)
    empty = [qid for qid, rows in answers.items()
             if any(not (r["verdict_humain"] or "").strip() for r in rows)]  # fmt: skip
    if empty:  # avant de lire le juge : la relecture reste en aveugle
        stop(f"verdict_humain vide, à remplir avant tout calcul : {', '.join(empty)}")
    meta_file = meta_path(sheet)
    if not meta_file.exists():
        stop(f"{meta_file} absent : le tirage de la feuille ne peut pas être contrôlé")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    present = {(qid, int(r["affirmation_no"])) for qid, rows in answers.items() for r in rows}
    missing = sorted({qid for qid, number in meta["lignes"] if (qid, number) not in present})
    if missing:
        stop(f"des lignes du tirage manquent dans {sheet} : {', '.join(missing)}")
    every = read_judgements(judgements)
    lines = [line for line in every
             if line.get("run") == meta["run"]
             and line["trace_sha"] == meta["traces"].get(line["id"])]  # fmt: skip
    ignored = len(every) - len(lines)
    if ignored:
        s = "s" if ignored > 1 else ""
        print(f"{ignored} jugement{s} d'un autre run ou d'une autre trace ignoré{s}")
    judges = {(line["modele"]["nom"], line["modele"]["version"], line["grille"]) for line in lines}
    if len(judges) > 1:
        raise SystemExit(f"plusieurs juges ou grilles dans {judgements} : un fichier par juge")
    latest = {line["id"]: line for line in lines}  # la dernière ligne d'une réponse l'emporte
    pairs = [
        _labels(sorted(rows, key=lambda r: int(r["affirmation_no"])), latest.get(qid))
        for qid, rows in answers.items()
    ]
    uncited = sum(v["verdict"] == "sans citation" for qid in answers
                  for v in latest.get(qid, {}).get("verdicts", []))  # fmt: skip
    pairs = [pair for pair in pairs if pair is not None]
    if not pairs:
        raise SystemExit("aucune réponse avec une affirmation citée : rien à comparer")
    confusion: dict[tuple[str, str], int] = {}
    humans, judged = [], []
    for human, verdict in pairs:
        confusion[human, verdict] = confusion.get((human, verdict), 0) + 1
        # Hors format ou non jugée : un désaccord, écrit comme le contraire de l'humain.
        if verdict not in (SUPPORTED, UNSUPPORTED):
            verdict = UNSUPPORTED if human == SUPPORTED else SUPPORTED
        humans.append(human)
        judged.append(verdict)
    result = agreement(humans, judged)
    n, kappa = result["n"], result["kappa"]
    if n < MIN_ANSWERS:
        decision = "essai, ne décide rien"
    elif (result["accord"] >= MIN_AGREEMENT and kappa is not None
          and kappa >= MIN_KAPPA - 1e-9):  # fmt: skip
        decision = "juge retenu"
    else:
        decision = "juge écarté"
    return {**result, "confusion": confusion, "decision": decision, "sans_citation": uncited}


def format_decision(result: dict) -> str:
    """Texte lisible de `decide`."""
    n = result["n"]
    kappa = result["motif"] if result["kappa"] is None else f"{result['kappa']:.3f}"
    lines = [
        f"accord {round(result['accord'] * n)}/{n} = {result['accord']:.3f} (par réponse) ; κ : {kappa}",
        f"affirmations sans citation : {result['sans_citation']} (hors accord et κ)",
        "confusion (humain -> juge) :",
    ]
    lines += [f"  {h} -> {j} : {c}" for (h, j), c in sorted(result["confusion"].items())]
    lines.append(
        f"D-030 (n >= {MIN_ANSWERS}, accord >= {MIN_AGREEMENT:.2f}, κ >= {MIN_KAPPA}) : "
        f"{result['decision']}"
    )
    return "\n".join(lines)


def main(argv=None, llm=None) -> None:
    """Point d'entrée ; `llm` (juge) est injectable pour les tests."""
    parser = argparse.ArgumentParser(description="Validation du juge (D-030).")
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("sample", help="feuille à relire en aveugle")
    s.add_argument("run")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--seed", type=int, default=0)
    j = commands.add_parser("judge", help="juge les réponses du run")
    j.add_argument("run")
    j.add_argument("--model", required=True)
    j.add_argument("--out", required=True)
    d = commands.add_parser("decide", help="accord, kappa et règle de D-030")
    d.add_argument("sheet")
    d.add_argument("judgements")
    args = parser.parse_args(argv)
    if args.command == "decide":
        print(format_decision(decide(args.sheet, args.judgements)))
    elif args.command == "sample":
        sample(args.run, args.out, args.n, args.seed)
    else:
        judge(args.run, args.model, args.out, llm)


if __name__ == "__main__":
    main()
