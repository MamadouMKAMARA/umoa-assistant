"""De l'enveloppe du routeur à ce que la page affiche. La page ne calcule et ne traduit rien."""
import re
import time

from src.router import ask as router

TITLES = {"textes": "Textes réglementaires", "chiffres": "Statistiques", "aucun": "Aucun module"}
NOT_NEITHER = "Cette question ne porte ni sur la réglementation bancaire ni sur les statistiques."
UNKNOWN_WORDS = re.compile(r"mots non compris : (« .*? »(?:, « .*? »)*)")
# Motif technique -> phrase. Les motifs qui dépendent du détail sont traités dans `_reason`.
REASONS = {
    "question non comprise": "Je n'ai pas bien compris la question.",
    "hors périmètre": "Cette question ne porte sur aucun chiffre que l'outil connaît.",
    "donnée absente": "Cette donnée n'est pas disponible pour cette demande.",
    "requête interdite": "Cette demande n'est pas permise : l'outil ne fait que lire les statistiques.",
    "requête invalide": "La recherche dans la base n'a pas abouti : aucun chiffre n'est donné.",
    "requête incohérente": "La recherche dans la base n'a pas abouti : aucun chiffre n'est donné.",
    "trop de lignes": "La demande est trop large : précisez le pays ou l'année.",
    "aucune disposition pertinente": "Les textes consultés ne contiennent rien d'assez proche de la question.",
    "abstention du LLM": "Le modèle dit que les passages trouvés ne permettent pas de répondre.",
    "oubli de citer": "La réponse du modèle ne citait pas ses sources : elle n'est pas affichée.",
    "citations invalides": "La réponse du modèle ne citait pas correctement ses sources : elle n'est pas affichée.",
    "réponse vide": "Le modèle n'a rien répondu.",
}
# Ce qui ne doit pas arriver jusqu'à la page : messages de programmes, commandes, adresses.
TECHNICAL = re.compile(r"https?://|Errno|Traceback|`|python -m")
SENTENCE = re.compile(r"(?<=[.;])(?=\s*\n)|(?<=\.)(?=\s+[A-ZÀ-ÖØ-Þ])")
MODEL_STATUS = "texte modèle, applicable selon la loi adoptée par chaque État"


def answer(question: str, modules: dict, registry, stats_dir=router.STATS_DIR, clock=time.perf_counter,
           chosen_series: bool = False):
    """(ce que la page affiche, trace du routeur). `chosen_series` : série proposée, choisie à l'écran."""
    start = clock()
    trace = _chosen(question, modules) if chosen_series else router.ask(question, modules, stats_dir)
    return _shown(trace, registry, clock() - start), trace


def _chosen(question: str, modules: dict) -> dict:
    """Comme `--choix` : la question proposée va au module des chiffres, sans repasser par le routeur."""
    envelope, _, module_trace = router._call("chiffres", modules["chiffres"], question)
    return {
        "trace_id": envelope["trace_id"], "question": question,
        "route": {"modules": "chiffres", "parties": {"chiffres": question},
                  "raisons": ["chiffres : série choisie à l'écran"]},
        "enveloppe": envelope, "modules": [module_trace] if module_trace else [], "schema_version": 2,
        "refus": envelope["refus"], "versions": router._versions(), "retour": None,
    }


def _shown(trace: dict, registry, seconds: float) -> dict:
    envelope, chosen, question = trace["enveloppe"], trace["route"], trace["question"]
    module = envelope["module"]
    received = list(chosen["parties"].values())
    parts = envelope.get("parties", [envelope])
    if "parties" in envelope:  # la copie réunie des avertissements sort aussi du serveur
        warnings = envelope["verification"]["avertissements"]
        envelope["verification"]["avertissements"] = _clean(warnings, None)
    shown = []
    for index, part in enumerate(parts):
        sent = received[index] if received else None
        view = _part(part, registry)
        # Question transmise : toujours pour une question mixte, sinon seulement si elle a changé.
        view["transmise"] = (sent or "(aucune)") if module == "mixte" or received and sent != question else None
        shown.append(view)
    return {"question": question, "module": module, "raisons": chosen["raisons"],
            "duree": f"{seconds:.1f}".replace(".", ",") + " s", "parties": shown, "enveloppe": envelope}


def _part(envelope: dict, registry) -> dict:
    lines = [line for line in envelope["texte"].split("\n") if line.strip()]
    figures = envelope["module"] == "chiffres"
    sources = [] if figures else [_source(source, registry) for source in envelope["sources"]]
    references = {source["unit_id"]: source["reference"] for source in sources}
    verification = envelope["verification"]
    motif = envelope["refus"]["motif"]
    reason = _reason(envelope["module"], motif, verification["avertissements"]) if envelope["refus"]["oui"] else ""
    details = verification["avertissements"] = _clean(verification["avertissements"], motif)
    for source, shown_source in zip(envelope["sources"], sources):
        answered = [a["texte"] for a in envelope["affirmations"] if shown_source["unit_id"] in a["citations"]]
        shown_source["article"] = _segments(source.get("article_entier", ""), " ".join(answered))
        shown_source["ouvert"] = any(mark for _, mark in shown_source["article"])
    return {
        "motif": reason, "details": [d.split("\nSéries proches :")[0] for d in details],
        "propositions": [p["question"] for p in envelope.get("propositions", [])],
        "module": envelope["module"], "titre": TITLES[envelope["module"]],
        "refus": envelope["refus"]["oui"],
        "paragraphes": [line for line in lines if not line.startswith("Source :")] if figures else [],
        "source_chiffres": next((line for line in lines if line.startswith("Source :")), ""),
        "affirmations": [{"texte": a["texte"], "renvois": [references[u] for u in a["citations"]]}
                         for a in envelope["affirmations"]],
        "sources": sources,
        "alerte_tete": _repealed([] if figures else envelope["sources"], bool(envelope["affirmations"])),
        "sql": envelope.get("sql"),
        "alertes": [f"{router.ABSENT} : {number}" for number in verification.get("nombres_absents", [])],
    }


def _source(source: dict, registry) -> dict:
    text = registry[source["texte_id"]]
    status = source["statut"]
    if "texte modèle" in text["emetteur"] and status == "en vigueur":
        status = MODEL_STATUS
    if source["remplace_par"]:
        status += f", remplacé par {source['remplace_par']}"
    return {"unit_id": source["unit_id"], "reference": f"{source['texte_id']}, {source['article']}",
            "titre": text["titre"], "statut": status[0].upper() + status[1:],
            "abroge": source["statut"] == "abrogé", "extrait": source["extrait"]}


def _clean(warnings: list[str], motif: str | None) -> list[str]:
    """Les avertissements montrables : sans message technique."""
    shown = []
    for warning in warnings:
        if "Chiffres sans modèle" in warning:
            why = "Ollama n'est pas lancé" if "Ollama ne répond pas" in warning else "Le modèle n'est pas installé"
            shown.append(f"{why} : chiffres lus sans modèle.")
        # Une requête refusée porte le message de la base : il reste au serveur.
        elif not (motif == "module indisponible" or str(motif).startswith("requête") or TECHNICAL.search(warning)):
            shown.append(warning)
    return shown


def _quantities(text: str) -> set:
    """Durées, taux et grands nombres (montants) : ce qu'on cherche dans l'article."""
    pairs = set().union(*(found for found, _ in router.quantities(text)))
    return pairs | {value for value in router._numbers(text, words=False) if value >= 1000}


def _segments(article: str, answered: str) -> list[list]:
    """L'article en morceaux [texte, surligné] : une phrase est surlignée si elle porte un délai,
    un taux ou un montant de la réponse."""
    wanted = _quantities(re.sub(r"\[[^\]]*\]", " ", answered))
    segments = []
    for sentence in SENTENCE.split(article):
        body = sentence.strip()
        if body and wanted & _quantities(body):
            before, _, after = sentence.partition(body)
            segments += [[before, False], [body, True], [after, False]]
        elif sentence:
            segments.append([sentence, False])
    return [segment for segment in segments if segment[0]]


def _repealed(sources: list[dict], answered: bool) -> str:
    """L'alerte à lire avant la réponse quand rien de ce qui est cité n'est en vigueur."""
    if not sources or any(source["statut"] != "abrogé" for source in sources):
        return ""
    subject = "Cette réponse s'appuie" if answered else "Les passages trouvés viennent"
    what = "un texte abrogé" if len({s["texte_id"] for s in sources}) == 1 else "des textes abrogés"
    replaced = " et ".join(sorted({s["remplace_par"] for s in sources if s["remplace_par"]}))
    start = f"{subject} seulement {'sur ' if answered else 'd’'}{what}"
    return start + (f", remplacé par {replaced}." if replaced else ".")


def _reason(module: str, motif: str, details: list[str]) -> str:
    """Le refus en une phrase simple."""
    detail = " ".join(details)
    if module == "aucun":
        return NOT_NEITHER
    if motif == "module indisponible":
        return _unavailable(module, detail)
    if motif == "question non comprise":
        if found := UNKNOWN_WORDS.search(detail):
            several = "»," in found[1]
            return f"Je ne comprends pas {'ces mots' if several else 'ce mot'} : {found[1]}."
        if detail.startswith(("précisez", "Je n'ai pas pu")):  # le routeur dit déjà quoi faire
            return detail[0].upper() + detail[1:] + "."
    if motif == "donnée absente":
        if detail.startswith("précisez"):
            return "Précisez l'année, ou demandez la dernière année disponible."
        if "(disponible :" in detail or detail.startswith("aucune donnée pour cette période"):
            return "Cette donnée n'est pas publiée pour cette année."
    if str(motif).startswith("JSON invalide"):
        return "La réponse du modèle est illisible : elle n'est pas affichée."
    return REASONS.get(motif, "L'outil ne peut pas répondre à cette question.")


def _unavailable(module: str, message: str) -> str:
    if "index absent" in message:
        return "L'index des textes est absent : la partie textes est indisponible."
    if "base des statistiques absente" in message:
        return "La base des statistiques est absente : la partie chiffres est indisponible."
    if "Ollama ne répond pas" in message:
        return (f"Ollama n'est pas lancé : la partie {module} est indisponible. "
                "Démarrez Ollama, puis reposez la question.")
    if "absent d'Ollama" in message:
        return f"Le modèle n'est pas installé dans Ollama : la partie {module} est indisponible."
    return f"La partie {module} n'a pas pu répondre."
