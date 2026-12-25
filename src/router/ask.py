"""Une question, le ou les modules qu'il faut, une seule réponse (phase 5, ticket 01).

Usage : `python -m src.router.ask "question" [--model M] [--no-llm]`

Un module est une fonction `question -> (enveloppe, texte affiché, trace)`.
"""
import argparse
import re
import shlex
import subprocess
import uuid
from pathlib import Path

from src.generation.answer import (LLM_MODEL, REFERENCE_INDEX_DIR, REFUSAL_REASON, REFUSAL_THRESHOLD, _envelope,
                                   _sources, _unit_id, answer_with_trace, best_score, default_search,
                                   format_envelope, index_versions, llm_model_problem, ollama_llm)
from src.registry import load_registry_or_exit
from src.retrieval.index import EMBEDDING_MODEL, ROOT, canonical_model, ollama_embed
from src.retrieval.pipeline import Pipeline
from src.router.route import route
from src.stats import ask as stats
from src.stats.download import STATS_DIR
from src.trace import git_state, trace_versions

TRACE_PATH = ROOT / "traces" / "routeur.jsonl"
UNSET = object()
ABSENT = "Ce nombre ne figure pas dans l'article cité"
SCALES = {"mille": 10**3, "million": 10**6, "milliard": 10**9}
WORDS = {word: n for n, word in enumerate(
    "un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize".split(), 1)}
WORDS |= {"une": 1, "vingt": 20, "trente": 30, "cinquante": 50, "cent": 100, "dix-sept": 17, "dix-huit": 18,
          "dix-neuf": 19, "vingt-quatre": 24, "quarante": 40, "quarante-cinq": 45, "quarante-huit": 48,
          "soixante": 60, "soixante-douze": 72, "quatre-vingt-dix": 90}
# Les plus longs d'abord : « dix-huit » avant « dix ».
SPELLED = sorted(WORDS, key=len, reverse=True)
GROUPED = r"\d{1,3}(?:[ .\u00a0\u202f]\d{3})+(?!\d)|\d+"
# « 1 000 000 », « 1.000.000 », « 2,5 millions », « un million ».
NUMBER = re.compile(rf"(?<![\w,.])({GROUPED}|(?:{'|'.join(SPELLED)})\b)"
                    rf"(?:,(\d+))?(?:\s*({'|'.join(SCALES)})s?\b)?", re.IGNORECASE)
# Une durée ou un taux : « six mois », « deux (2) mois », « de deux à six ans ». « un », « une » n'en
# font pas partie : ce sont d'abord des articles.
AMOUNT = rf"(?:{GROUPED}|(?:{'|'.join(w for w in SPELLED if w not in ('un', 'une'))})\b)(?:,\d+)?"
QUANTITY = re.compile(rf"(?<![\w,.-])({AMOUNT})(?:\s*\(\s*\d+\s*\))?(?:\s+(?:à|ou)\s+({AMOUNT})(?:\s*\(\s*\d+\s*\))?)?"
                      r"\s*(jours?\b|mois\b|ans?\b|années?\b|heures?\b|%|pour cent\b)", re.IGNORECASE)
UNITS = {"jour": "jour", "mois": "mois", "moi": "mois", "an": "an", "année": "an", "heure": "heure", "%": "%",
         "pour cent": "%"}


def _value(written: str) -> float:
    written = written.lower()
    if written in WORDS:
        return WORDS[written]
    whole, _, decimals = written.partition(",")
    return int(re.sub(r"\D", "", whole)) + (int(decimals) / 10 ** len(decimals) if decimals else 0)


def quantities(text: str) -> list[tuple[set[tuple[float, str]], str]]:
    """Les durées et les taux d'un texte : ({(valeur, unité)}, écriture)."""
    found = []
    for match in QUANTITY.finditer(text):
        unit = match[3].lower()
        unit = UNITS.get(unit) or UNITS[unit.rstrip("s")]
        found.append(({(_value(number), unit) for number in match.group(1, 2) if number}, match[0]))
    return found


def _numbers(text: str, words: bool) -> dict[float, str]:
    """Les nombres d'un texte (valeur -> écriture). `words` : lire aussi « dix » sans « million »."""
    found = {}
    for match in NUMBER.finditer(text.replace("(", " ").replace(")", " ")):
        digits, decimals, scale = match[1].lower(), match[2], match[3]
        if digits in WORDS and not (scale or words):
            continue
        value = WORDS[digits] if digits in WORDS else int(re.sub(r"\D", "", digits))
        if decimals:
            value += int(decimals) / 10 ** len(decimals)
        found[value * SCALES.get((scale or "").lower(), 1)] = match[0].strip()
    return found


def unsupported_numbers(answer: str, passages: list[str]) -> list[str]:
    """Les nombres de la réponse (hors renvois « [1] » et listes) absents des passages cités."""
    answer = re.sub(r"\[[\d, ]+\]|^\s*\d+[.)]\s", " ", answer, flags=re.MULTILINE)
    source = " ".join(passages)
    # Une durée ou un taux doit se retrouver avec son unité : un « 6. » de liste ne prouve pas « six mois ».
    pairs = set().union(*(found for found, _ in quantities(source)))
    missing = [written for found, written in quantities(answer) if not found <= pairs]
    known = _numbers(source, words=True)
    rest = _numbers(QUANTITY.sub(" ", answer), words=False)
    return missing + [written for value, written in rest.items() if value not in known]

def _merged(parts: list[dict]) -> dict:
    """L'enveloppe `mixte` : chaque phrase et chaque source restent dans leur partie."""
    refused = all(part["refus"]["oui"] for part in parts)
    return {
        "trace_id": str(uuid.uuid4()), "module": "mixte",
        "refus": {"oui": refused, "motif": " ; ".join(
            f"{p['module']} : {p['refus']['motif']}" for p in parts) if refused else None},
        "texte": "\n\n".join(part["texte"] for part in parts if part["texte"]),
        "affirmations": [{"module": p["module"], **a} for p in parts for a in p["affirmations"]],
        "sources": [{"module": p["module"], **s} for p in parts for s in p["sources"]],
        "verification": {"avertissements": [f"{p['module']} : {w}" for p in parts
                                            for w in p["verification"]["avertissements"]]},
        "parties": parts,
    }


def _refusal(name: str, reason: str, detail: str) -> tuple[dict, str, None]:
    envelope = {**_envelope(refus=reason), "module": name}
    envelope["verification"]["avertissements"] = [detail]
    return envelope, f"Refus : {reason}\n{detail}", None


def _call(name: str, module, question: str) -> tuple[dict, str, dict | None]:
    """Un module en panne (Ollama arrêté, index absent) ne doit pas faire taire l'autre."""
    try:
        return module(question)
    except (Exception, SystemExit) as error:
        return _refusal(name, "module indisponible", str(error))


def _flagged(envelope: dict, shown: str) -> str:
    """Dans une réponse mixte, un nombre sans appui est signalé à côté de la réponse."""
    lines = [f"{ABSENT} : {number}" for number in envelope["verification"].get("nombres_absents", [])]
    envelope["verification"]["avertissements"] += lines
    return "\n".join([*lines, shown])


def _introduced(name: str, part: str | None, reasons: list[str]) -> str:
    """Ce que la partie a reçu et pourquoi, affiché avant sa réponse."""
    other = {"textes": "chiffres", "chiffres": "textes"}[name]
    why = [reason for reason in reasons
           if reason.startswith((f"{name} :", "mixte :")) and f"la partie {other}" not in reason]
    return f"Question transmise : {part or '(aucune)'}\nPourquoi : {' ; '.join(why)}"


def _versions() -> dict:
    try:
        commit, dirty = git_state(ROOT)
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return trace_versions(git_commit=commit, git_dirty=dirty)


def ask(question: str, modules: dict, stats_dir=STATS_DIR) -> dict:
    """La trace complète : `route`, `enveloppe` (D-017) et `affichage`."""
    chosen = route(question, stats_dir)
    answers = [_call(name, modules[name], part) if part else _refusal(name, "question non comprise", chosen.blocage)
               for name, part in chosen.parties.items()]
    if not answers:
        envelope = {**_envelope(refus="hors périmètre"), "module": "aucun"}
        shown = f"Refus : hors périmètre\n{chosen.raisons[0]}"
    elif len(answers) == 1:
        envelope, shown, _ = answers[0]
        if (sent := next(iter(chosen.parties.values()))) != question:
            shown = f"{_introduced(envelope['module'], sent, chosen.raisons)}\n{shown}"
    else:
        answers = [(part, _flagged(part, text), trace) for part, text, trace in answers]
        envelope = _merged([part for part, _, _ in answers])
        shown = "\n\n".join(
            f"== Partie {name} ==\n{_introduced(name, part, chosen.raisons)}\n{answer[1]}"
            for (name, part), answer in zip(chosen.parties.items(), answers))
    return {
        "trace_id": envelope["trace_id"], "question": question,
        "route": {"modules": chosen.modules, "parties": chosen.parties, "raisons": chosen.raisons},
        "enveloppe": envelope, "affichage": shown,
        "modules": [trace for _, _, trace in answers if trace],
        "schema_version": 2, "refus": envelope["refus"], "versions": _versions(), "retour": None,
    }


def figures_module(llm, stats_dir=STATS_DIR, embed=None, warning=None, trace_path=None):
    """Le module des chiffres (`src.stats.ask`) ; `llm=None` : requête tirée de la question."""

    def call(question: str):
        if not (base := Path(stats_dir) / "stats.sqlite").exists():
            raise RuntimeError(f"base des statistiques absente ({base}) : lancer `python -m src.stats.load`.")
        trace = stats.ask(question, llm, stats_dir, embed)
        stats._append(Path(trace_path or stats.TRACE_PATH), trace)  # `--choix` y relit la liste montrée
        envelope = trace["enveloppe"]
        shown = stats.format_answer(envelope).replace(
            "Relancez avec --choix N.", f"Relancez : python -m src.stats.ask {shlex.quote(question)}"
                                        f"{'' if llm else ' --no-llm'} --choix N.")
        if warning:
            envelope["verification"]["avertissements"].append(warning)
            shown = f"{warning}\n{shown}"
        return envelope, shown, trace

    return call


def texts_module(model, no_llm=False, search=None, llm=None, registry=None, list_models=None):
    """Le module des textes. Sans modèle de réponse, les passages trouvés sont montrés tels quels."""

    def call(question: str):
        nonlocal registry, search
        if not no_llm and llm is None and (problem := llm_model_problem(model, list_models)):
            raise RuntimeError(problem)
        registry = registry or load_registry_or_exit(ROOT / "corpus" / "inventaire.csv")
        try:
            search = search or default_search(text_ids=sorted(registry.ids()))
            if no_llm:
                return _passages(search(question, 5), registry)
            trace, candidates = answer_with_trace(
                question, Pipeline({"dense": search}, k=5), llm or ollama_llm(model), registry,
                threshold=REFUSAL_THRESHOLD, index_info=index_versions(REFERENCE_INDEX_DIR))
        except FileNotFoundError as error:
            raise RuntimeError(f"index absent ({error}) : lancer `python -m src.retrieval.index build`.") from error
        except ConnectionError as error:
            raise RuntimeError(f"Ollama ne répond pas ({error}) : la recherche a besoin de `ollama serve`.") from error
        envelope = trace["enveloppe"]
        cited = {unit for affirmation in envelope["affirmations"] for unit in affirmation["citations"]}
        # Le numéro du texte et de l'article font partie de la source citée.
        passages = [f"{c['texte_id']} {c['articles']} {c['texte']}" for c in candidates if _unit_id(c) in cited]
        envelope["verification"]["nombres_absents"] = unsupported_numbers(envelope["texte"], passages)
        _attach_articles(envelope, candidates)
        return envelope, format_envelope(envelope, candidates), trace

    return call


def _attach_articles(envelope: dict, chunks: list[dict]) -> None:
    """Le texte entier de chaque disposition citée (un passage par disposition dans l'index de référence)."""
    for source in envelope["sources"]:
        source["article_entier"] = "\n".join(c["texte"] for c in chunks if _unit_id(c) == source["unit_id"])


def _passages(chunks: list[dict], registry) -> tuple[dict, str, None]:
    """Les passages trouvés, avec le même seuil de refus que la réponse rédigée."""
    best = best_score(chunks)
    if best is None or best < REFUSAL_THRESHOLD:
        envelope = _envelope(refus=REFUSAL_REASON)
        return envelope, format_envelope(envelope, chunks), None
    cited = [{"citations": [_unit_id(chunk)]} for chunk in chunks]
    envelope = _envelope(sources=_sources(chunks, cited, registry))
    _attach_articles(envelope, chunks)
    text = "Passages trouvés (sans modèle : aucune réponse rédigée)." + format_envelope(envelope, chunks)
    return envelope, text, None


def build_modules(model=LLM_MODEL, no_llm=False, stats_dir=STATS_DIR, figures_trace_path=None, search=None,
                  llm=None, registry=None, embed=UNSET, list_models=None) -> dict:
    """Les deux modules, tels que la ligne de commande et l'interface locale les appellent."""
    embed = ollama_embed(EMBEDDING_MODEL) if embed is UNSET else embed  # propositions de séries seulement
    figures_llm, warning = llm, None
    if no_llm:
        figures_llm = None
    elif llm is None:
        if problem := llm_model_problem(model, list_models):
            warning = f"Chiffres sans modèle : {problem}"
        else:
            figures_llm = ollama_llm(model)
    return {
        "textes": texts_module(model, no_llm, search, llm, registry, list_models),
        "chiffres": figures_module(figures_llm, stats_dir, embed, warning, figures_trace_path),
    }


def main(argv=None, stats_dir=STATS_DIR, trace_path=None, figures_trace_path=None, search=None, llm=None,
         registry=None, embed=UNSET, list_models=None) -> None:
    """`python -m src.router.ask "question"` ; tout ce qui touche un modèle est injectable (tests)."""
    parser = argparse.ArgumentParser(description="Répond par les textes, les chiffres ou les deux.")
    parser.add_argument("question", help="la question, entre guillemets")
    parser.add_argument("--model", type=canonical_model, default=LLM_MODEL, help="modèle local (Ollama)")
    parser.add_argument("--no-llm", action="store_true", help="sans modèle de réponse")
    args = parser.parse_args(argv)
    modules = build_modules(args.model, args.no_llm, stats_dir, figures_trace_path, search, llm, registry, embed,
                            list_models)
    trace = ask(args.question, modules, stats_dir)
    print(trace.pop("affichage"))
    stats._append(Path(trace_path or TRACE_PATH), trace)


if __name__ == "__main__":
    main()
