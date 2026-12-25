"""Évaluation des questions chiffrées en une commande (ticket 06).

Usage : `python -m src.stats.evaluate --llm {reference,none,ollama} [--model M] [--ids …] [--run NOM]`

`reference` rejoue `sql_reference` à travers les mêmes contrôles (tout sauf le LLM) ; `none`
construit la requête depuis la question, sans modèle ; `ollama` interroge le modèle local.
"""
import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import yaml

from src.generation.answer import LLM_MODEL, ollama_llm, require_llm_model
from src.retrieval.index import EMBEDDING_MODEL, ROOT, canonical_model, embedding_digest, ollama_embed
from src.stats.ask import INSTRUCTION, OUT_OF_SCOPE, ask
from src.stats.download import STATS_DIR, read_csv
from src.stats.load import COUNTRIES
from src.stats.propose import VECTORS

QUESTIONS = ROOT / "eval" / "questions_chiffres.csv"
EXPERIMENTS = ROOT / "experiments"
TRIAL = "essai, pas un résultat"
# Les 20 premières questions ont servi à écrire les règles : elles sont comptées à part.
TUNING = {f"S{number:03d}" for number in range(1, 21)}
# Compteur -> (verdict, porte sur les questions à refuser ?)
COUNTS = {"exactes": ("exacte", False), "fausses": ("fausse", False), "refus_a_tort": ("refus à tort", False),
          "refus_corrects": ("refus correct", True),
          "refus_mauvais_motif": ("refus, mauvais motif", True),
          "reponses_a_refuser": ("réponse à une question à refuser", True)}
# Motif écrit en tête de `notes` d'une question à refuser -> motif attendu de l'enveloppe.
REASONS = {"donnée absente": "donnée absente", "hors périmètre": "hors périmètre",
           "pays hors zone": "hors périmètre", "question non chiffrée": "hors périmètre"}
FIELDS = ["id", "type", "verdict", "cause", "attendu", "rendu", "code", "motif", "detail", "sql", "serie_proposee"]


def reference_sql(question: dict) -> str:
    """La requête de référence ; pour un refus sur une donnée, la lecture de la cellule visée."""
    if question["sql_reference"]:
        return question["sql_reference"]
    if not question["code_source"]:
        return OUT_OF_SCOPE
    source, (year, _, month) = question["code_source"], question["periode"].partition("-")
    country = COUNTRIES[source[0]].replace("'", "''")
    return (f"SELECT pays, annee, valeur FROM stats WHERE code='{source[3:]}' AND pays='{country}' "
            f"AND annee={int(year)} AND mois={int(month or 0)}")


def _series(code_source: str) -> str:
    """« KKKSR3072A0BP;… » ou « *SR1041A0BP » -> le code sans le préfixe du pays."""
    first = code_source.split(";")[0]
    return first[1:] if first.startswith("*") else first[3:]


def differences(question: dict, result: dict) -> list[str]:
    """Ce qui rend la réponse fausse : série, unité, valeur ou pays."""
    expected = [float(text) for text in question["reponse_attendue"].split(";")]
    countries = [name.strip() for name in question["entites"].split(";")]
    tolerance = float(question["tolerance"]) + 1e-9
    found = []
    if result["code"] != _series(question["code_source"]):
        found.append(f"série {result['code']} au lieu de {_series(question['code_source'])}")
    if result["unite"] != question["unite"]:
        found.append(f"unité « {result['unite']} » au lieu de « {question['unite']} »")
    values = result["valeurs"]
    if len(values) != len(expected) or any(abs(a - b) > tolerance for a, b in zip(values, expected)):
        found.append("valeur différente")
    # Dans un classement, l'ordre des pays compte.
    same = (result["pays"] == countries if question["type"] == "classement"
            else set(result["pays"]) == set(countries))
    if not same:
        found.append(f"pays {result['pays']} au lieu de {countries}")
    if set(result["periodes"]) != set(question["periode"].split(";")):
        found.append(f"période {result['periodes']} au lieu de {question['periode']}")
    return found


def proposed_rank(question: dict, envelope: dict) -> int | str:
    """Rang (depuis 1) de la série attendue parmi les propositions, ou vide."""
    expected = _series(question["code_source"])
    return next((rank for rank, p in enumerate(envelope["propositions"], 1) if p["code"] == expected), "")


def judge(question: dict, envelope: dict) -> dict:
    refused, result, detail = envelope["refus"]["oui"], envelope["resultat"], ""
    if question["type"] == "refus":
        expected = next((motif for start, motif in REASONS.items() if question["notes"].startswith(start)), None)
        if expected is None:
            raise SystemExit(f"{question['id']} : `notes` ne commence pas par un motif de refus connu")
        if not refused:
            verdict = "réponse à une question à refuser"
        elif envelope["refus"]["motif"] == expected:
            verdict = "refus correct"
        else:
            verdict = "refus, mauvais motif"
    elif refused:
        verdict = "refus à tort"
    else:
        problems = differences(question, result)
        verdict, detail = ("fausse", " ; ".join(problems)) if problems else ("exacte", "")
    if refused:
        detail = " ; ".join(envelope["verification"]["avertissements"])
    return {"id": question["id"], "type": question["type"], "verdict": verdict,
            "attendu": question["reponse_attendue"],
            "rendu": " ; ".join(f"{v:.10g}" for v in result["valeurs"]) if result else "",
            "code": result["code"] if result else "", "motif": envelope["refus"]["motif"] or "",
            "detail": detail, "sql": envelope["sql"] or "",
            "serie_proposee": proposed_rank(question, envelope) if verdict == "refus à tort" else ""}


def cause(question: dict, trace: dict, verdict: str) -> str:
    """Pourquoi la réponse manque son but ; vide quand elle est exacte ou bien refusée."""
    if verdict in ("exacte", "refus correct"):
        return ""
    if verdict == "refus, mauvais motif":
        return "refus au mauvais motif"
    if verdict == "réponse à une question à refuser":
        return "réponse au lieu d'un refus"
    envelope, reading = trace["enveloppe"], trace["lecture"] or {}
    refused, result = envelope["refus"]["oui"], envelope["resultat"]
    if refused and reading.get("non_compris") and envelope["refus"]["motif"] in ("question non comprise",
                                                                                "hors périmètre"):
        return "mot non compris"
    # Refusée : ce que la lecture avait retenu ; répondue : ce que la réponse porte.
    codes = reading.get("candidats", [])[:1] if refused else [result["code"]]
    periods = ([f"{year}-{month:02d}" if month else str(year) for year, month in reading.get("periodes", [])]
               if refused else result["periodes"])
    if codes and codes[0] != _series(question["code_source"]):
        return "autre série"
    if periods and set(periods) != set(question["periode"].split(";")):
        return "autre période"
    return "autre"


def errors(rows: list[dict]) -> dict:
    """type de question -> cause -> identifiants."""
    found = {}
    for row in rows:
        if row["cause"]:
            found.setdefault(row["type"], {}).setdefault(row["cause"], []).append(row["id"])
    return found


def count(rows: list[dict]) -> dict:
    """Toujours « n sur N » : N est le nombre de questions chiffrées, ou de questions à refuser."""
    result = {}
    for name, (verdict, refusal) in COUNTS.items():
        total = sum((row["type"] == "refus") == refusal for row in rows)
        result[name] = f"{sum(row['verdict'] == verdict for row in rows)} sur {total}"
    return result


def _extraction_date(stats_dir) -> str:
    path = Path(stats_dir).resolve() / "bceao.sqlite"
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        return connection.execute("SELECT MAX(date_extraction) FROM tableau").fetchone()[0]
    finally:
        connection.close()


def _vectors_sha(stats_dir) -> str | None:
    path = Path(stats_dir) / VECTORS
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def main(argv=None, llm=None, stats_dir=STATS_DIR, questions_path=QUESTIONS, experiments_dir=EXPERIMENTS,
         digest=embedding_digest, embed=None) -> int:
    parser = argparse.ArgumentParser(description="Évalue les questions chiffrées.")
    parser.add_argument("--llm", required=True, choices=("reference", "none", "ollama"))
    parser.add_argument("--model", type=canonical_model, default=LLM_MODEL, help="modèle local (Ollama)")
    parser.add_argument("--ids", nargs="+", help="essai sur ces questions seulement")
    parser.add_argument("--run", help="nom du dossier dans experiments/")
    args = parser.parse_args(argv)
    questions = read_csv(Path(questions_path))
    if args.ids:
        if unknown := set(args.ids) - {q["id"] for q in questions}:
            parser.error(f"identifiants inconnus : {', '.join(sorted(unknown))}")
        questions = [q for q in questions if q["id"] in args.ids]
    folder = Path(experiments_dir) / (args.run or f"chiffres-{args.llm}")
    if (folder / "metrics.json").exists():
        parser.error(f"{folder} contient déjà un résultat : choisir un autre --run")
    model = model_digest = None
    if args.llm == "ollama":
        if llm is None:
            require_llm_model(args.model)
            llm = ollama_llm(args.model)
        model, model_digest = args.model, digest(args.model)

    embed = embed or ollama_embed(EMBEDDING_MODEL)  # appelé seulement pour proposer des séries
    rows, versions, proposable = [], {}, 0
    for question in questions:
        if args.llm == "reference":
            used = lambda prompt, sql=reference_sql(question): sql  # noqa: E731
        else:
            used = llm if args.llm == "ollama" else None
        trace = ask(question["question"], used, stats_dir, embed)
        versions = trace["versions"]
        rows.append(judge(question, trace["enveloppe"]))
        rows[-1]["cause"] = cause(question, trace, rows[-1]["verdict"])
        proposable += rows[-1]["verdict"] == "refus à tort" and trace["enveloppe"]["proposable"]

    by_type = {kind: count([r for r in rows if r["type"] == kind]) for kind in dict.fromkeys(r["type"] for r in rows)}
    metrics = {"essai": bool(args.ids), "mention": TRIAL if args.ids else None, "questions": len(rows),
               "global": count(rows), "par_type": by_type, "erreurs": errors(rows),
               "par_lot": {name: count(group) for name, group in (
                   ("réglage", [r for r in rows if r["id"] in TUNING]),
                   ("nouvelles", [r for r in rows if r["id"] not in TUNING])) if group},
               # À part : une proposition n'est pas une réponse, elle ne compte jamais parmi les exactes.
               # N : les seuls refus à tort qui pouvaient porter une proposition.
               "bonne_serie_proposee": f"{sum(bool(r['serie_proposee']) for r in rows)} sur {proposable}"}
    config = {"llm": args.llm, "modele": model, "empreinte_modele": model_digest,
              "empreinte_base": hashlib.sha256((Path(stats_dir) / "stats.sqlite").read_bytes()).hexdigest(),
              "date_extraction": _extraction_date(stats_dir),
              "empreinte_vecteurs": _vectors_sha(stats_dir),
              "version_consigne": hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest(),
              "commit": versions.get("git_commit"), "depot_modifie": versions.get("git_dirty"),
              "essai": bool(args.ids), "ids": [r["id"] for r in rows]}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                                        encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    with (folder / "per_question.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if args.ids:
        print(TRIAL.upper(), f"({TRIAL})")
    for row in rows:
        print(f"{row['id']:5} {row['type']:12} {row['verdict']:14} {row['motif']} {row['detail']}".rstrip())
    print("global : " + ", ".join(f"{name} {text}" for name, text in metrics["global"].items()))
    for lot, counts in metrics["par_lot"].items():
        print(f"{lot} : " + ", ".join(f"{name} {text}" for name, text in counts.items()))
    for kind, counts in by_type.items():
        print(f"{kind} : " + ", ".join(f"{name} {text}" for name, text in counts.items()
                                       if not text.endswith(" sur 0")))
    for kind, causes in metrics["erreurs"].items():
        for name, ids in causes.items():
            print(f"erreurs, {kind}, {name} : {', '.join(ids)}")
    print(f"refus à tort : bonne série proposée {metrics['bonne_serie_proposee']}")
    failed = any(row["verdict"] not in ("exacte", "refus correct") for row in rows)
    return 1 if args.llm == "reference" and failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
