"""Réponse en ligne de commande : recherche, prompt, LLM local (ticket 07)."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from src.retrieval.index import (
    EMBEDDING_MODEL,
    ROOT,
    canonical_model,
    check_fresh,
    embedding_digest,
    _same_model,
    ollama_embed,
)
from src.ingest.cleaning import rules_sha
from src.registry import load_registry_or_exit
from src.retrieval.pipeline import Pipeline
from src.trace import git_state, trace_stage, trace_versions
from src.retrieval.index import load as load_index

# Index de la référence `nettoyage` (D-019) : dispositions, pages nettoyées, bge-m3.
REFERENCE_INDEX_DIR = ROOT / "indexes" / "bge-m3-dispositions-nettoyage"
TRACE_PATH = ROOT / "traces" / "cli.jsonl"  # une ligne JSON par appel de la ligne de commande

INSTRUCTION = (
    "Réponds à la question seulement à partir des passages ci-dessous. "
    "Les passages sont numérotés [1], [2]… Termine chaque phrase par le numéro du passage qui "
    "l'appuie, entre crochets, par exemple [1] ou [2][3]. "
    "Si les passages ne permettent pas de répondre, réponds : je ne sais pas. "
    "Quand tu cites un texte abrogé, signale-le et nomme le texte qui le remplace."
)

# Variante pour les formats `json` et `json-contraint` : mêmes règles, mais la sortie est un objet JSON.
INSTRUCTION_JSON = (
    "Réponds à la question seulement à partir des passages ci-dessous. "
    "Les passages sont numérotés [1], [2]… "
    'Réponds par un objet JSON {"abstention": booléen, "affirmations": [{"texte": phrase, '
    '"passages": [numéros]}]}, sans aucun autre texte. Chaque affirmation est une phrase et '
    "porte dans « passages » les numéros des passages qui l'appuient, par exemple [1] ou [2, 3]. "
    'Si les passages ne permettent pas de répondre, réponds {"abstention": true, "affirmations": []}. '
    "Quand tu cites un texte abrogé, signale-le et nomme le texte qui le remplace."
)


def instruction_for(output_format: str) -> str:
    """La consigne du format de sortie : marqueurs `[n]` ou JSON."""
    return INSTRUCTION if output_format == "marqueurs" else INSTRUCTION_JSON


def build_prompt(question: str, chunks: list[dict], registry, output_format: str = "marqueurs") -> str:
    """Assemble la consigne, les passages (dans l'ordre du classement) puis la question.

    Le statut de chaque texte est lu dans le `registry` (D-016), pas dans le chunk.
    """
    passages = "\n\n".join(
        f"[{n}] {_header(c, registry)}\n{c['texte']}" for n, c in enumerate(chunks, start=1)
    )
    return f"{instruction_for(output_format)}\n\nPassages :\n\n{passages}\n\nQuestion : {question}"


def _where(chunk: dict) -> str:
    """Où se trouve le passage : « art. 5, 6 », ou les parties s'il n'y a pas d'article."""
    if chunk["articles"]:
        return "art. " + ", ".join(str(a) for a in chunk["articles"])
    return ", ".join(chunk["parties"])


def _header(chunk: dict, registry) -> str:
    """En-tête d'un passage : `[LBC-01, art. 5, 6, en vigueur]`."""
    where = _where(chunk)
    text = registry[chunk["texte_id"]]
    status = text["statut"]
    if text["remplace_par"]:
        status += f", remplacé par {text['remplace_par']}"
    return f"[{chunk['texte_id']}, {where}, {status}]"


# Marqueur : [1], [ 1 ], [1, 2]. Non traités : [Passage 1], (1), [1-3] (le numéro est alors perdu).
MARKER = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
AFTER_STOP = re.compile(r"([.!?])((?:\s*" + MARKER.pattern + r")+)")
# Une phrase finit par . ! ? suivi d'une majuscule (espace facultatif), ou par un saut de ligne ;
# on ne coupe pas avant un chiffre (« art. 5 »).
SENTENCE_END = re.compile(r"(?<=[.!?])\s*(?=[A-ZÀ-ÖØ-Þ])|\n+")


def split_affirmations(output: str) -> list[tuple[str, list[int]]]:
    """Découpe la sortie du LLM en phrases : (texte sans marqueurs, numéros cités dans l'ordre).

    Les marqueurs placés après le point (« Phrase A. [1] ») sont ramenés avant lui ; un
    fragment fait seulement de marqueurs s'ajoute à la phrase précédente.
    """
    result: list[tuple[str, list[int]]] = []
    for sentence in SENTENCE_END.split(AFTER_STOP.sub(lambda m: re.sub(r"\s+", "", m[2]) + m[1], output.strip())):
        numbers = [int(n) for marker in MARKER.findall(sentence) for n in re.findall(r"\d+", marker)]
        text = re.sub(r"\s+([.!?,;])", r"\1", MARKER.sub("", sentence)).strip()
        if re.search(r"\w", text):  # un reste de seule ponctuation n'est pas une phrase
            result.append((text, numbers))
        elif result:
            result[-1][1].extend(numbers)
    return result


REFUSAL_REASON = "aucune disposition pertinente"
# Seuil de refus : fixé par le run de calibrage (ticket 10). PROVISOIRE : le jeu de test n'a que
# 2 questions de refus (Q025, Q030) ; à revoir en phase 3. `None` : pas de refus par seuil.
# Valeur du run `experiments/reponse/` (calibrage du 2026-12-18 : plus petit meilleur score des
# questions qui ont une réponse = 0,5196 (Q017), moins 0,01, arrondi au centième). Q025 et Q030
# (0,553 et 0,539) passent au-dessus : sur ce jeu, le seuil ne refuse rien.
REFUSAL_THRESHOLD = 0.5


OUTPUT_FORMATS = ("marqueurs", "json", "json-contraint")
DEFAULT_OUTPUT_FORMAT = "marqueurs"
# JSON Schema de la sortie JSON : abstention, puis des affirmations avec les numéros de passages.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "abstention": {"type": "boolean"},
        "affirmations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "texte": {"type": "string", "minLength": 1},
                    "passages": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["texte", "passages"],
            },
        },
    },
    "required": ["abstention", "affirmations"],
}


FENCE = re.compile(r"\A\s*```(?:json)?\s*\n?(.*?)\s*```\s*\Z", re.DOTALL)


def parse_json_output(output: str) -> tuple[list[tuple[str, list[int]]], bool, list[int]]:
    """Lit la sortie JSON du LLM : (phrases, abstention, tous les numéros émis).

    Les phrases ont la même forme que `split_affirmations` : (texte sans marqueurs, numéros).
    Une affirmation sans aucun mot ajoute ses numéros à la précédente. Une seule clôture
    markdown ```json … ``` autour de l'objet est tolérée. Lève `ValueError("JSON invalide : …")`
    si le JSON est tronqué ou ne suit pas le schéma (`ANSWER_SCHEMA`). Les numéros ne sont pas
    comparés au nombre de passages ici.
    """
    fence = FENCE.match(output)
    try:
        data = json.loads(fence[1] if fence else output)
    except ValueError as error:
        raise ValueError(f"JSON invalide : non lisible ({error})") from error
    if not isinstance(data, dict):
        raise ValueError("JSON invalide : un objet est attendu")
    if not isinstance(data.get("abstention"), bool):
        raise ValueError("JSON invalide : clé « abstention » (booléen) absente")
    if not isinstance(data.get("affirmations"), list):
        raise ValueError("JSON invalide : clé « affirmations » (liste) absente")
    sentences: list[tuple[str, list[int]]] = []
    emitted: list[int] = []
    for item in data["affirmations"]:
        if not isinstance(item, dict) or not isinstance(item.get("texte"), str):
            raise ValueError("JSON invalide : une affirmation sans « texte »")
        passages = item.get("passages")
        if not isinstance(passages, list) or not all(
            isinstance(n, int) and not isinstance(n, bool) for n in passages
        ):
            raise ValueError("JSON invalide : « passages » doit être une liste de numéros")
        emitted += passages
        text = re.sub(r"\s+([.!?,;])", r"\1", MARKER.sub("", item["texte"])).strip()  # marqueurs écrits : ignorés
        if re.search(r"\w", text):
            sentences.append((text, list(passages)))
        elif sentences:  # comme `split_affirmations` : le reste sans mot s'ajoute à la phrase précédente
            sentences[-1][1].extend(passages)
    return sentences, data["abstention"], emitted


def canonical_text(sentences: list[tuple[str, list[int]]]) -> str:
    """Texte en marqueurs reconstitué : « Phrase A [1]. Phrase B [2][3]. » (marqueurs avant la ponctuation finale)."""
    parts = []
    for text, numbers in sentences:
        markers = "".join(f"[{n}]" for n in numbers)
        stop = text[-1] if text and text[-1] in ".!?" else ""
        parts.append(f"{text[: len(text) - len(stop)]} {markers}{stop}" if markers else text)
    return " ".join(parts)


def answer(
    question: str, search, llm, registry, k: int = 5, threshold: float | None = None,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> dict:  # fmt: skip
    """Cherche `k` passages, interroge le `llm` (prompt -> texte) et rend l'enveloppe (D-017).

    Si le meilleur score de la dernière étape est strictement sous `threshold` (ou s'il n'y a
    aucun passage), l'enveloppe est un refus `aucune disposition pertinente` et le `llm` n'est
    pas appelé ; `verification["seuil"]` garde le meilleur score et le seuil. `None` : pas de
    contrôle.
    """
    chunks = search(question, k)
    if threshold is not None:
        best = best_score(chunks)
        if best is None or best < threshold:
            verification = _envelope()["verification"]
            verification["seuil"] = {"meilleur_score": best, "seuil": threshold}
            return _envelope(refus=REFUSAL_REASON, verification=verification)
    output = llm(build_prompt(question, chunks, registry, output_format))
    emitted: list[int] = []
    if output_format == "marqueurs":
        sentences = split_affirmations(output)
    else:
        try:
            sentences, abstained, emitted = parse_json_output(output)
        except ValueError as error:
            return _envelope(refus=str(error))
        if abstained:  # le champ d'abstention remplace la formule « je ne sais pas »
            return _envelope(refus="abstention du LLM")
        outside = sorted({n for _, numbers in sentences for n in numbers if not 1 <= n <= len(chunks)})
        if outside:
            return _envelope(refus=f"JSON invalide : passage {outside[0]} hors de la liste (1 à {len(chunks)})")
        output = canonical_text(sentences)
    if not sentences:  # ni phrase ni abstention : « [1] » seul est un oubli de citer, le vide une réponse vide
        forgot = bool(emitted) if output_format != "marqueurs" else bool(MARKER.search(output))
        return _envelope(refus="oubli de citer" if forgot else "réponse vide")
    affirmations, invalid = [], []
    for text, numbers in sentences:
        valid = []
        for n in numbers:
            problem = _marker_problem(n, chunks)
            if problem is None:
                valid.append(_unit_id(chunks[n - 1]))
            else:
                unit_id = _unit_id(chunks[n - 1]) if problem == "non citable" else None
                invalid.append({"marqueur": n, "unit_id": unit_id, "motif": problem})
        affirmations.append({"texte": text, "citations": list(dict.fromkeys(valid))})
    verification = {
        "citations_invalides": invalid, "affirmations_sans_citation": [],
        "avertissements": list(
            dict.fromkeys(f"citation [{i['marqueur']}] invalide : {i['motif']}" for i in invalid)
        ),
    }  # fmt: skip
    if not any(numbers for _, numbers in sentences):
        verification["avertissements"].append("aucune citation")
    if not any(a["citations"] for a in affirmations):
        if ABSTENTION in " ".join(output.lower().split()):  # espaces normalisés, insécable compris
            return _envelope(refus="abstention du LLM")
        if not any(numbers for _, numbers in sentences):  # du texte, mais aucun marqueur
            return _envelope(refus="oubli de citer", verification=verification)
        return _envelope(refus="citations invalides", verification=verification)
    # Réponse gardée : chaque phrase sans citation valide est signalée (une seule suffit à la garder).
    unsourced = [a["texte"] for a in affirmations if not a["citations"]]
    verification["affirmations_sans_citation"] = unsourced
    verification["avertissements"] += [
        f"affirmation sans citation : « {_excerpt(t, WARNING_CHARS)} »" for t in unsourced
    ]
    return _envelope(
        texte=output, affirmations=affirmations, sources=_sources(chunks, affirmations, registry),
        verification=verification,
    )  # fmt: skip


def _marker_problem(n: int, chunks: list[dict]) -> str | None:
    """Pourquoi le marqueur `[n]` est invalide (`hors contexte`, `non citable`), `None` s'il est valide."""
    if not 1 <= n <= len(chunks):
        return "hors contexte"
    return None if chunks[n - 1].get("citable") else "non citable"


def count_markers(output: str, chunks: list[dict], output_format: str = DEFAULT_OUTPUT_FORMAT) -> tuple[int, int]:
    """(marqueurs émis, marqueurs valides) dans la sortie brute du LLM, avec la règle de `answer()`.

    Un marqueur est valide s'il désigne un des `chunks` fournis et que celui-ci est citable ;
    chaque occurrence compte (`[1][1]` fait deux). En JSON, ce sont les numéros de `passages` ;
    un JSON invalide compte zéro.
    """
    if output_format == "marqueurs":
        numbers = [int(n) for marker in MARKER.findall(output) for n in re.findall(r"\d+", marker)]
    else:
        try:
            numbers = parse_json_output(output)[2]
        except ValueError:
            numbers = []
    return len(numbers), sum(_marker_problem(n, chunks) is None for n in numbers)


def best_score(chunks: list[dict]) -> float | None:
    """Meilleur score de la dernière étape du pipeline ; `None` s'il n'y a aucun passage.

    Les scores NaN sont ignorés ; `None` aussi s'ils le sont tous (refus). La dernière étape se lit dans `scores` du candidat : `rerank`, sinon `fused`, sinon le
    score de la recherche seule (`score`).
    """
    scores = [x for x in map(_last_stage_score, chunks) if not math.isnan(x)]  # NaN fausserait max
    return max(scores) if scores else None


def _last_stage_score(chunk: dict) -> float:
    scores = chunk.get("scores", {})
    for stage in ("rerank", "fused"):
        if scores.get(stage) is not None:
            return scores[stage]
    return chunk["score"]


def _envelope(refus=None, texte="", affirmations=(), sources=(), verification=None) -> dict:
    """L'enveloppe de D-017 ; un refus (motif donné) rend un texte, des affirmations et des sources vides."""
    return {
        "trace_id": str(uuid.uuid4()), "module": "textes",
        "refus": {"oui": refus is not None, "motif": refus},
        "texte": texte, "affirmations": list(affirmations), "sources": list(sources),
        "verification": verification
        or {"citations_invalides": [], "affirmations_sans_citation": [], "avertissements": []},
    }  # fmt: skip


def _sources(chunks: list[dict], affirmations: list[dict], registry) -> list[dict]:
    """Une source par disposition citée, dans l'ordre de première citation ; statut lu dans le registre."""
    by_unit = {_unit_id(c): c for c in chunks}
    cited = list(dict.fromkeys(u for a in affirmations for u in a["citations"]))
    sources = []
    for unit_id in cited:
        c = by_unit[unit_id]
        text = registry[c["texte_id"]]
        sources.append(
            {
                "unit_id": unit_id, "texte_id": c["texte_id"], "article": _where(c),
                "statut": text["statut"], "remplace_par": text["remplace_par"] or None,
                "extrait": _excerpt(c["texte"]),
            }
        )  # fmt: skip
    return sources


EXCERPT_CHARS = 300
WARNING_CHARS = 60  # début de l'affirmation non sourcée cité dans l'avertissement
ABSTENTION = "je ne sais pas"


def _excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    """Les `limit` premiers caractères, coupés à la fin d'un mot (« … » si le texte est coupé)."""
    text = " ".join(text.split())  # tout blanc (saut de ligne, tabulation) devient une espace : une seule ligne
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if not cut[-1].isspace() and not text[limit].isspace():  # un mot est coupé : on recule
        cut = cut.rsplit(None, 1)[0]  # sans blanc du tout : coupe nette
    return cut.rstrip() + "…"


def _unit_id(chunk: dict) -> str:
    """Identifiant de la disposition ; la baseline, sans `unit_id`, retombe sur le `chunk_id`."""
    return chunk.get("unit_id", chunk["chunk_id"])


LLM_OPTIONS = {"temperature": 0, "num_ctx": 8192}  # partagées avec la config des runs de réponse
LLM_MODEL = "qwen2.5:3b"  # modèle de réponse par défaut ; `--model` le remplace


def installed_models() -> list[str]:
    """Noms des modèles que le serveur Ollama local propose (lève une erreur s'il ne répond pas)."""
    import ollama

    return [m.model for m in ollama.list().models]


def llm_model_problem(model: str, list_models=None) -> str | None:
    """Le message d'erreur (avec la commande qui le règle) si `model` n'est pas utilisable, sinon `None`.

    `list_models` (par défaut `installed_models`) est injectable (tests).
    """
    try:
        names = (list_models or installed_models)()
    except Exception as error:  # serveur arrêté, bibliothèque absente…
        return f"Ollama ne répond pas ({error}) : lancer `ollama serve`."
    if any(_same_model(name, model) for name in names):
        return None
    return f"modèle {model} absent d'Ollama : lancer `ollama pull {model}`."


def require_llm_model(model: str, list_models=None) -> None:
    """Quitte avec le code 2 et le message sur stderr (sans trace Python) si `model` n'est pas utilisable."""
    problem = llm_model_problem(model, list_models)
    if problem:
        print(problem, file=sys.stderr)
        raise SystemExit(2)


def ollama_llm(model: str = LLM_MODEL, output_format: str = DEFAULT_OUTPUT_FORMAT, client=None):
    """LLM local via Ollama (D-004), température 0 pour des réponses reproductibles.

    En `json-contraint`, `ANSWER_SCHEMA` est passé au moteur (champ `format`) : il ne peut
    générer que du JSON conforme. `client` (objet avec `generate`) est injectable (tests).
    """
    if client is None:
        import ollama as client

    extra = {"format": ANSWER_SCHEMA} if output_format == "json-contraint" else {}

    def llm(prompt: str) -> str:
        return client.generate(model=model, prompt=prompt, options=dict(LLM_OPTIONS), **extra)["response"]

    llm.model_name = model  # nommé dans la trace (`versions.llm_model`)
    return llm


def default_search(
    index_dir=REFERENCE_INDEX_DIR, embed=None, digest=None, corpus_dir=ROOT / "corpus" / "processed",
    text_ids=None, model=EMBEDDING_MODEL,
):  # fmt: skip
    """Recherche dense sur l'index de la référence `nettoyage`, après les mêmes contrôles de fraîcheur que le run.

    Refuse un `pages.jsonl` modifié depuis le build et un autre digest du modèle d'embedding.
    `embed` et `digest` sont injectables (tests). Sans `text_ids`, les identifiants viennent du
    registre (`corpus/inventaire.csv`, contrôlé par `load_registry_or_exit`).
    """
    index = load_index(index_dir, embed or ollama_embed(model), model)
    # Mêmes pages nettoyées que celles de l'index (contrôle du run d'évaluation).
    if index.chunking.get("cleaning") and index.chunking.get("cleaning_sha") != rules_sha():
        raise SystemExit(
            "index construit avec d'autres règles de nettoyage (cleaning_sha différent) : "
            "le reconstruire avec `python -m src.retrieval.index build --cleaning`."
        )
    if text_ids is None:
        text_ids = sorted(load_registry_or_exit(ROOT / "corpus" / "inventaire.csv").ids())
    try:
        check_fresh(index, corpus_dir, text_ids, (digest or embedding_digest)(model))
    except ValueError as error:
        raise SystemExit(str(error)) from error
    return index.search


def format_envelope(envelope: dict, chunks: list[dict]) -> str:
    """Le texte lisible : réponse, puis sources `[n] LBC-01, art. 5 (en vigueur) : extrait`, puis avertissements.

    `n` est le numéro du passage dans le prompt (celui des marqueurs du texte) ; un refus
    est affiché avec son motif, sans sources.
    """
    lines = []
    if envelope["refus"]["oui"]:
        lines.append(f"Refus : {envelope['refus']['motif']}")
    else:
        lines.append(envelope["texte"])
    if envelope["sources"]:
        position = {_unit_id(c): n for n, c in enumerate(chunks, start=1)}
        lines += ["", "Sources :"]
        for s in envelope["sources"]:
            status = s["statut"] + (f", remplacé par {s['remplace_par']}" if s["remplace_par"] else "")
            lines.append(f"[{position[s['unit_id']]}] {s['texte_id']}, {s['article']} ({status}) : {s['extrait']}")
    if envelope["verification"]["avertissements"]:
        lines += ["", "Avertissements :"]
        lines += [f"- {w}" for w in envelope["verification"]["avertissements"]]
    return "\n".join(lines)


def index_versions(index_dir) -> dict:
    """`index_sha`, `embedding_model`, `embedding_digest` lus dans `meta.json` (`None` si absent)."""
    try:
        meta = json.loads((Path(index_dir) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, TypeError):  # TypeError : pas d'index (recherche injectée)
        return {"index_sha": None, "embedding_model": None, "embedding_digest": None}
    return {
        "index_sha": meta.get("chunks_sha"), "embedding_model": meta.get("model"),
        "embedding_digest": meta.get("digest"),
    }  # fmt: skip


def _versions(registry, root=ROOT, git=None, **known) -> dict:
    """Le bloc `versions` de la trace : commit git (`None` hors dépôt), inventaire, plus `known`.

    `git` (commit, dirty) évite de lire le dépôt (tests).
    """
    try:
        commit, dirty = git or git_state(root)
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return trace_versions(git_commit=commit, git_dirty=dirty, inventory_sha=registry.sha256, **known)


def _config_sha(llm_model, threshold=None, output_format=DEFAULT_OUTPUT_FORMAT) -> str:
    """Empreinte de la configuration de la ligne de commande (k, pipeline, index, LLM, seuil, format).

    Le format n'entre dans l'empreinte que s'il n'est pas celui par défaut : les runs
    d'avant le ticket 08 gardent la même empreinte.
    """
    config = {
        "k": 5, "pipeline": {"retrievers": ["dense"], "fusion": "none", "reranker": "none"},
        "index": REFERENCE_INDEX_DIR.name, "llm_model": llm_model,
        "refusal_threshold": threshold,
    }  # fmt: skip
    if output_format != DEFAULT_OUTPUT_FORMAT:
        config["output_format"] = output_format
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def answer_with_trace(
    question: str, pipeline, llm, registry, threshold=None, index_info=None, git=None,
    clock=time.perf_counter, output_format: str = DEFAULT_OUTPUT_FORMAT,
) -> tuple[dict, list[dict]]:  # fmt: skip
    """Répond à une question et construit sa trace (D-017, point 5) ; rend (trace, candidats).

    Partagée par la ligne de commande et le run de réponse. Sans appel du LLM (refus par
    seuil), `prompt` et `sortie_llm` valent `None` et la trace n'a pas d'étape `generation`.
    """
    prompts: list[str] = []
    outputs: list[str] = []
    generation_ms: list[float] = []
    run: dict = {}

    def recording_search(q: str, k: int) -> list[dict]:
        run.update(pipeline.run(q, k))
        return run["candidates"]

    def recording_llm(prompt: str) -> str:
        prompts.append(prompt)
        start = clock()
        outputs.append(llm(prompt))
        generation_ms.append((clock() - start) * 1000)
        return outputs[-1]

    envelope = answer(
        question, recording_search, recording_llm, registry, k=5, threshold=threshold,
        output_format=output_format,
    )  # fmt: skip
    model = getattr(llm, "model_name", None)
    trace = {
        "schema_version": 2, "trace_id": envelope["trace_id"], "question": question,
        "versions": _versions(
            registry, git=git, **(index_info or index_versions(None)), llm_model=model,
            prompt_sha=hashlib.sha256(instruction_for(output_format).encode("utf-8")).hexdigest(),
            config_sha=_config_sha(model, threshold, output_format),
        ),
        "stages": [trace_stage(stage) for stage in run["stages"]]
        + ([{"name": "generation", "duration_ms": generation_ms[0]}] if generation_ms else []),
        "prompt": prompts[0] if prompts else None,  # pas de prompt si refus par seuil
        "sortie_llm": outputs[0] if outputs else None,
        "refus": envelope["refus"], "verification": envelope["verification"],
        "enveloppe": envelope, "retour": None,
    }  # fmt: skip
    return trace, run["candidates"]


def main(
    argv: list[str] | None = None, search=None, llm=None, inventory=None, trace_path=None,
    list_models=None,
) -> None:
    """`python -m src.generation.answer "question"` : affiche l'enveloppe, écrit sa trace.

    `search`, `llm`, `inventory` (chemin de l'inventaire) et `trace_path` (par défaut
    `traces/cli.jsonl`, une ligne JSON ajoutée par appel) sont injectables (tests) ; par
    défaut : l'index `bge-m3`, le modèle `--model` (`qwen2.5:3b` sans l'option) et
    `corpus/inventaire.csv`. Un inventaire incohérent est refusé avant toute recherche. Sans `llm`
    injecté, un modèle absent d'Ollama (ou un serveur muet) quitte avec le code 2 ; `list_models`
    (liste des modèles installés) est injectable.
    """
    uses_reference_index = search is None
    parser = argparse.ArgumentParser(description="Répond à une question sur la réglementation.")
    parser.add_argument("question", help="la question, entre guillemets")
    parser.add_argument("--format", dest="output_format", choices=OUTPUT_FORMATS,
                        default=DEFAULT_OUTPUT_FORMAT, help="format de sortie du LLM")  # fmt: skip
    parser.add_argument("--model", type=canonical_model, default=LLM_MODEL, help="modèle de réponse (Ollama)")
    args = parser.parse_args(argv)
    registry = load_registry_or_exit(inventory or ROOT / "corpus" / "inventaire.csv")
    if llm is None:
        require_llm_model(args.model, list_models)
    try:
        search = search or default_search(text_ids=sorted(registry.ids()))
    except FileNotFoundError as error:
        raise SystemExit(
            f"index absent ({error}) : lancer `python -m src.retrieval.index build`."
        ) from error
    index_info = (
        index_versions(REFERENCE_INDEX_DIR) if uses_reference_index else index_versions(None)
    )
    llm = llm or ollama_llm(args.model, output_format=args.output_format)
    trace, candidates = answer_with_trace(
        args.question, Pipeline({"dense": search}, k=5), llm, registry,
        threshold=REFUSAL_THRESHOLD, index_info=index_info, output_format=args.output_format,
    )  # fmt: skip
    print(format_envelope(trace["enveloppe"], candidates))
    path = Path(trace_path or TRACE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
