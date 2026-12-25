"""Générateur de questions candidates (ticket 10 de la phase 3, D-034).

Outil d'annotation : un LLM générateur, sans autre contexte que le texte des dispositions
(une ou plusieurs), propose des questions difficiles d'un type demandé. Les candidates vont dans un fichier à
relire, jamais dans `eval/questions.csv`. Le LLM est injecté : un appelable `prompt -> str`.
"""
import argparse
import csv
import json
import re
from pathlib import Path

from src.ingest.cross_refs import extract_refs
from src.registry import load_registry_or_exit
from src.retrieval.index import _same_model
from src.eval.questions import NEAR_DUPLICATE_ROUGE_L, load_questions, _words, rouge_l

# Types à une disposition (`GENERATED_TYPES`) et à plusieurs (`MULTI_TYPES`).
# `refus` (invérifiable, D-034) s'écrit à la main.
GENERATED_TYPES = ("simple", "synonyme", "piège")
MULTI_TYPES = ("multi-textes", "renvoi", "version")

# Colonnes de `eval/questions.csv` puis colonnes de traçabilité des candidates.
CANDIDATE_COLUMNS = (
    "id", "question", "reponse_attendue", "texte_id", "article", "attendus", "type_question",
    "difficulte", "notes", "jeu", "niveau", "origine", "relecteur",
    "modele_generateur", "disposition_source", "evolution",
)  # fmt: skip

GENERATION_INSTRUCTION = (
    "Voici le texte d'une disposition réglementaire. Écris {n} questions difficiles, de type "
    "« {type} », auxquelles cette disposition répond. Réponds en JSON : "
    '{{"questions": ["...", "..."]}}.\n\nDisposition :\n{text}'
)

EVOLUTION_INSTRUCTION = (
    "Voici une question sur une disposition réglementaire. Rends-la plus difficile en ajoutant "
    "une contrainte ou une étape de raisonnement, sans changer la disposition visée. Réponds en "
    'JSON : {{"question": "...", "contrainte": "..."}}.\n\nQuestion : {question}\n\n'
    "Disposition :\n{text}"
)


MULTI_INSTRUCTION = (
    "Voici plusieurs dispositions réglementaires. Écris {n} questions difficiles, de type "
    "« {type} » : on ne peut y répondre qu'en croisant toutes les dispositions. {rule}"
    "Pour chaque question, donne la réponse et, pour chaque disposition, une citation copiée mot "
    "pour mot de son texte (au moins {minimum} caractères). Réponds en JSON : "
    '{{"questions": [{{"question": "...", "reponse": "...", "extraits": {{{quotes}}}}}]}}.'
    "\n\n{provisions}"
)

TYPE_RULES = {
    "multi-textes": "",
    "renvoi": "La première disposition renvoie aux autres : la question ne donne pas le numéro "
    "des articles visés. ",
    "version": "La réponse suit le texte en vigueur ; le texte abrogé ne sert que d'historique. ",
}
MIN_EXTRACT_LENGTH = 20


def multi_prompt(units, requested_type, status_of, n=3):
    """Le prompt du générateur pour plusieurs dispositions (aussi pour un générateur hors Ollama)."""
    provisions = "\n\n".join(
        f"Disposition {u['unit_id']} (statut : {status_of(u['texte_id'])}) :\n{u['texte']}" for u in units
    )
    quotes = ", ".join(f'"{u["unit_id"]}": "..."' for u in units)
    return MULTI_INSTRUCTION.format(
        n=n, type=requested_type, rule=TYPE_RULES[requested_type], minimum=MIN_EXTRACT_LENGTH,
        quotes=quotes, provisions=provisions,
    )  # fmt: skip


def _parse_json(reply):
    """Le JSON d'une réponse du LLM, ou None si la sortie est hors format (jamais inventée)."""
    if isinstance(reply, str):  # les petits modèles entourent souvent le JSON de balises ```json
        fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", reply, flags=re.DOTALL)
        reply = fenced.group(1) if fenced else reply
    try:
        return json.loads(reply)
    except (TypeError, ValueError):
        return None


def _duplicate_of(question, existing_questions, rows):
    """Compteur du rapport si la question est un quasi-doublon (ROUGE-L), sinon None."""
    words = _words(question)
    for counter, others in (("duplicate_existing", existing_questions), ("duplicate_candidate", rows)):
        if any(rouge_l(words, _words(o["question"])) > NEAR_DUPLICATE_ROUGE_L for o in others):
            return counter
    return None


def _check_models(generator_model, judge_model, answer_model):
    for role, other in (("le juge", judge_model), ("le LLM de réponse", answer_model)):
        if _same_model(generator_model, other):
            raise ValueError(
                f"le générateur ({generator_model}) est le même modèle que {role} ({other}) : "
                "biais d'auto-préférence, D-034"
            )


def generate_candidates(
    unit, requested_type, llm, *, generator_model, judge_model, answer_model,
    existing_questions, n=3,
):  # fmt: skip
    """Questions candidates pour une disposition ; rend `(lignes, rapport)`."""
    _check_models(generator_model, judge_model, answer_model)
    if requested_type not in GENERATED_TYPES:
        raise ValueError(
            f"type {requested_type!r} non générable avec une seule disposition : refus (invérifiable, "
            "D-034) s'écrit à la main et les types qui demandent plusieurs dispositions s'obtiennent "
            f"en répétant --unit ; types admis : {list(GENERATED_TYPES)}"
        )
    prompt = GENERATION_INSTRUCTION.format(n=n, type=requested_type, text=unit["texte"])
    generated = _parse_json(llm(prompt))
    report = {"invalid_generation": 0, "invalid_evolution": 0,
              "duplicate_existing": 0, "duplicate_candidate": 0}  # fmt: skip
    if not isinstance(generated, dict) or not isinstance(generated.get("questions"), list):
        report["invalid_generation"] = 1
        return [], report
    rows = []
    for original in generated["questions"]:
        if not isinstance(original, str) or not original.strip():
            report["invalid_generation"] += 1
            continue
        evolved = _parse_json(llm(EVOLUTION_INSTRUCTION.format(question=original, text=unit["texte"])))
        if not isinstance(evolved, dict) or not all(
            isinstance(evolved.get(key), str) and evolved[key].strip() for key in ("question", "contrainte")
        ):
            report["invalid_evolution"] += 1
            continue
        question = evolved["question"]
        duplicate = _duplicate_of(question, existing_questions, rows)
        if duplicate:
            report[duplicate] += 1
            continue
        number = len(rows) + 1
        rows.append({
            "id": f"CAND{number:03}", "question": question, "reponse_attendue": "",
            "texte_id": unit["texte_id"], "article": f"Article {unit['article']}",
            "attendus": f"{unit['texte_id']}:{unit['article']}", "type_question": requested_type,
            "difficulte": "", "notes": "", "jeu": "", "niveau": "", "origine": "llm-relu",
            "relecteur": "", "modele_generateur": generator_model,
            "disposition_source": unit["unit_id"], "evolution": f"origine : {original} | contrainte : {evolved['contrainte']}",
        })  # fmt: skip
    return rows, report


def _normalise(text):
    """Blancs et apostrophes normalisés, pour chercher un extrait tel quel."""
    return " ".join(text.replace("’", "'").split())


def _is_anchored(extract, unit, units):
    """Extrait assez long, dans le corps de sa disposition et dans aucune autre du lot."""
    if not isinstance(extract, str):
        return False
    quoted = _normalise(extract)
    if len(quoted) < MIN_EXTRACT_LENGTH or quoted not in _normalise(unit["texte"]):
        return False
    if any(quoted in _normalise(other["texte"]) for other in units if other is not unit):
        return False
    title, _, body = unit["texte"].strip().partition("\n")
    # La première ligne est le titre ; une disposition d'une seule ligne n'a que son corps.
    return not body or quoted not in _normalise(title) or quoted in _normalise(body)


_UNITS = (
    "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize "
    "dix-sept dix-huit dix-neuf"
).split()
_TENS = {2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante"}


def _spell(number):
    """Le nombre en toutes lettres (1 à 999), mots séparés par des espaces, sans « s » final."""
    if number >= 100:
        hundreds, rest = divmod(number, 100)
        words = ([_UNITS[hundreds]] if hundreds > 1 else []) + ["cent"] + ([_spell(rest)] if rest else [])
    elif number < 20:
        words = [_UNITS[number]]
    else:
        ten, unit = divmod(number, 10)
        if ten in (7, 9):  # soixante-douze, quatre-vingt-onze
            ten, unit = ten - 1, unit + 10
        words = ["quatre vingt" if ten == 8 else _TENS[ten]]
        if unit:
            if unit in (1, 11) and ten != 8:
                words.append("et")
            words.append(_spell(unit))
    return " ".join(words).replace("-", " ")


_NUMBER_WORDS = {word for name in [*_UNITS, *_TENS.values(), "cent"] for word in name.split("-")}


def _spelled_numbers(text):
    """Les suites entières de mots-nombres : « soixante douze » ne contient pas « douze »."""
    words = [re.sub(r"^(vingt|cent)s$", r"\1", w) for w in re.findall(r"\w+", text)]
    runs, run = [], []
    for position, word in enumerate(words):
        following = words[position + 1] if position + 1 < len(words) else ""
        if word in _NUMBER_WORDS or (word == "et" and run and following in ("un", "une", "onze")):
            run.append("un" if word == "une" else word)
        elif run:
            runs.append(" ".join(run))
            run = []
    return set(runs + ([" ".join(run)] if run else []))


def _names_target(question, targets):
    """La question donne-t-elle le numéro d'un article visé, en chiffres ou en lettres ?"""
    lowered = re.sub(r"\bart\b\.?", "article ", question.lower())
    ranged = {number for _, number in extract_refs(lowered, "")}  # « articles 70 à 75 »
    spelled = _spelled_numbers(lowered)
    for number in {u["article"] for u in targets}:
        if number in ranged:
            return True
        if number == 1:  # « un », « premier » sont des mots courants : seulement après « article »
            if re.search(r"\barticles?\s+(?:premier|ier|1er|un)\b|(?<!\d)1(?!\d|er)", lowered):
                return True
        elif re.search(rf"(?<!\d){number}(?!\d)", lowered) or _spell(number) in spelled:
            return True
    return False


def generate_multi_candidates(
    units, requested_type, llm, *, generator_model, judge_model, answer_model,
    existing_questions, status_of, n=3,
):  # fmt: skip
    """Questions candidates qui croisent plusieurs dispositions ; rend `(lignes, rapport)`."""
    _check_models(generator_model, judge_model, answer_model)
    if requested_type not in MULTI_TYPES:
        raise ValueError(f"type {requested_type!r} : types admis avec plusieurs dispositions : {list(MULTI_TYPES)}")
    ids = [unit["unit_id"] for unit in units]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError(f"il faut au moins 2 dispositions différentes, chacune une seule fois : {ids}")
    if requested_type == "multi-textes" and len({unit["texte_id"] for unit in units}) < 2:
        raise ValueError(f"une question multi-textes demande au moins 2 textes différents : {ids}")
    statuses = [status_of(unit["texte_id"]) for unit in units]
    if requested_type == "version" and not {"abrogé", "en vigueur"} <= set(statuses):
        raise ValueError(f"une question version demande un texte abrogé et un en vigueur : {ids} -> {statuses}")
    if requested_type == "renvoi":
        cited = set(extract_refs(units[0]["texte"], units[0]["texte_id"]))
        uncited = [u["unit_id"] for u in units[1:] if (u["texte_id"], u["article"]) not in cited]
        if uncited:
            raise ValueError(f"renvoi : {ids[0]} ne cite pas {', '.join(uncited)}")
    generated = _parse_json(llm(multi_prompt(units, requested_type, status_of, n)))
    # Deux dispositions d'un même article ne font qu'un couple attendu.
    pairs = list(dict.fromkeys((u["texte_id"], u["article"]) for u in units))
    notes = "à relire"
    repealed = dict.fromkeys(u["texte_id"] for u, status in zip(units, statuses) if status == "abrogé")
    if requested_type == "multi-textes" and repealed:
        notes += f" ; contient un texte abrogé : {', '.join(repealed)}"
    report = {"invalid_generation": 0, "unsupported": 0, "names_target": 0,
              "duplicate_existing": 0, "duplicate_candidate": 0}  # fmt: skip
    rows = []
    if not isinstance(generated, dict) or not isinstance(generated.get("questions"), list):
        report["invalid_generation"] = 1
        return rows, report
    for item in generated["questions"]:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(key), str) and item[key].strip() for key in ("question", "reponse")
        ):
            report["invalid_generation"] += 1
            continue
        extracts = item.get("extraits")
        if not isinstance(extracts, dict) or not all(
            _is_anchored(extracts.get(u["unit_id"]), u, units) for u in units
        ):
            report["unsupported"] += 1
            continue
        if requested_type == "renvoi" and _names_target(item["question"], units[1:]):
            report["names_target"] += 1
            continue
        duplicate = _duplicate_of(item["question"], existing_questions, rows)
        if duplicate:
            report[duplicate] += 1
            continue
        rows.append({
            "id": f"CAND{len(rows) + 1:03}", "question": item["question"], "reponse_attendue": item["reponse"],
            "texte_id": " ; ".join(texte_id for texte_id, _ in pairs),
            "article": " ; ".join(f"Article {article}" for _, article in pairs),
            "attendus": " ; ".join(f"{texte_id}:{article}" for texte_id, article in pairs),
            "type_question": requested_type, "difficulte": "", "notes": notes, "jeu": "",
            "niveau": "", "origine": "llm-relu", "relecteur": "", "modele_generateur": generator_model,
            "disposition_source": " ; ".join(ids),
            "evolution": "extraits : " + " | ".join(f"{i} « {item['extraits'][i]} »" for i in ids),
        })  # fmt: skip
    return rows, report


def read_candidates(path) -> list[dict]:
    """Les candidates déjà présentes dans le fichier à relire (liste vide s'il n'existe pas)."""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_candidates(rows, path, questions_path) -> None:
    """Ajoute les candidates au fichier à relire (CSV, colonnes du jeu + traçabilité).

    Un fichier existant n'est jamais écrasé : les lignes sont ajoutées à la suite et leurs `id`
    continuent la numérotation. Refuse d'écrire dans le fichier du jeu de questions : rien n'y
    entre sans relecture.
    """
    if Path(path).exists() and Path(path).samefile(questions_path):  # même inode : casse, liens, `..`
        raise ValueError(f"{path} est le fichier du jeu de questions : écrire dans un fichier à relire")
    present = read_candidates(path)
    numbers = [int(r["id"][4:]) for r in present if r["id"].startswith("CAND") and r["id"][4:].isdigit()]
    start = max(numbers, default=0)
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CANDIDATE_COLUMNS)
        if f.tell() == 0:  # fichier neuf ou vide : en-tête
            writer.writeheader()
        for offset, row in enumerate(rows, start=1):
            writer.writerow({**row, "id": f"CAND{start + offset:03}"})


def load_unit(unit_id, index_dir):
    """La disposition `unit_id` lue dans les chunks de l'index de référence."""
    chunks_path = Path(index_dir) / "chunks.jsonl"
    if not chunks_path.exists():
        raise SystemExit(
            f"index absent : {chunks_path} (le construire : python -m src.retrieval.index build "
            "--chunking dispositions --cleaning)"
        )
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            if chunk["unit_id"] != unit_id:
                continue
            if not chunk["citable"]:
                raise SystemExit(f"{unit_id} n'est pas citable (préambule) : pas d'attendu possible")
            if not chunk["articles"]:
                raise SystemExit(f"{unit_id} est sans article (annexe) : pas d'attendu `texte:article` possible")
            return {"unit_id": unit_id, "texte_id": chunk["texte_id"], "article": chunk["articles"][0],
                    "citable": True, "texte": chunk["texte"]}  # fmt: skip
    raise SystemExit(f"disposition {unit_id} introuvable dans {index_dir}")


def main(argv=None) -> None:
    """Ligne de commande : `python -m src.eval.generator --unit ID --type T --model M --judge-model J --out F`."""
    from src.generation.answer import LLM_OPTIONS, REFERENCE_INDEX_DIR
    from src.probe import LLM_MODEL
    from src.retrieval.index import ROOT

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--unit", required=True, action="append", dest="units",
        help="unit_id, ex. LBC-01:art-3 ; répéter pour multi-textes, renvoi, version",
    )  # fmt: skip
    parser.add_argument("--reply-file", help="réponse JSON déjà produite hors Ollama (plusieurs dispositions)")
    parser.add_argument("--type", required=True, dest="requested_type")
    parser.add_argument("--model", required=True, help="modèle Ollama générateur")
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--answer-model", default=LLM_MODEL)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--out", required=True, help="fichier à relire (pas eval/questions.csv)")
    args = parser.parse_args(argv)
    questions_path = ROOT / "eval" / "questions.csv"
    units = [load_unit(unit_id, REFERENCE_INDEX_DIR) for unit_id in args.units]

    def llm(prompt: str) -> str:
        if args.reply_file:  # réponse d'un modèle extérieur (D-047) : Ollama n'est pas importé
            return Path(args.reply_file).read_text(encoding="utf-8")
        import ollama

        # format="json" : Ollama contraint la sortie à du JSON
        return ollama.generate(
            model=args.model, prompt=prompt, format="json", options=dict(LLM_OPTIONS)
        )["response"]

    common = {
        "generator_model": args.model, "judge_model": args.judge_model, "answer_model": args.answer_model,
        "existing_questions": [*load_questions(questions_path), *read_candidates(args.out)], "n": args.n,
    }  # fmt: skip
    if len(units) > 1 or args.reply_file:
        registry = load_registry_or_exit(ROOT / "corpus" / "inventaire.csv")
        rows, report = generate_multi_candidates(
            units, args.requested_type, llm, status_of=lambda texte_id: registry[texte_id]["statut"], **common
        )
    else:
        rows, report = generate_candidates(units[0], args.requested_type, llm, **common)
    write_candidates(rows, args.out, questions_path)
    print(f"{len(rows)} candidates ajoutées à {args.out} ; rapport : {report}")


if __name__ == "__main__":
    main()
