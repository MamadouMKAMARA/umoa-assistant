"""Juge de fidélité (ticket 14) : un appel du LLM par affirmation, grille `juge-fidelite/1`."""
import unicodedata

from src.retrieval.index import embedding_digest

JUDGE_OPTIONS = {"temperature": 0, "num_ctx": 8192}  # propres au juge, consignées dans chaque résultat

GRID_VERSION = "juge-fidelite/1"  # toute modification de la grille change cette version

PROMPT = """Tu es un juge de fidélité pour un assistant sur la réglementation bancaire de l'UMOA.

Question posée : {question}

Affirmation à juger : {affirmation}

Passages cités par l'affirmation :
{passages}

Consigne :
- Juge UNIQUEMENT à partir des passages ci-dessus, jamais à partir de tes connaissances.
  Une affirmation plausible ou vraie, mais absente des passages, est NON APPUYÉE.
- APPUYÉE : tout ce que dit l'affirmation se lit dans les passages, ou s'en déduit
  directement (reformulation, synonyme, résumé fidèle).
- NON APPUYÉE : au moins un élément manque ou contredit les passages : un chiffre, un
  seuil, un délai, une obligation, un sujet (qui est obligé), une condition, une exception
  oubliée qui change le sens, ou un renvoi au mauvais article ou au mauvais texte.
- Ignore le style, la longueur et la langue de l'affirmation.
- Ne juge pas si l'affirmation répond bien à la question : seulement si les passages
  l'appuient.

Réponds exactement sur deux lignes, sans rien d'autre :
RAISONNEMENT : <une à trois phrases, en citant le passage utile>
VERDICT : APPUYÉE | NON APPUYÉE"""


def _fold(text: str) -> str:
    """Minuscules sans accents : « APPUYÉE » et « appuyee » se lisent pareil."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    folded = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(folded.split()).strip("*-. ")  # blancs regroupés ; gras, tiret, point retirés


VERDICTS = {"appuyee": "appuyée", "non appuyee": "non appuyée"}
CATEGORIES = ("appuyée", "non appuyée", "hors format", "sans citation")


def parse_output(output: str) -> tuple[str, str]:
    """(verdict, raisonnement) lus dans la sortie brute ; verdict `hors format` si illisible.

    Lignes `VERDICT` : casse, accents, gras, point final et blancs tolérés. Valeur inconnue,
    aucune ligne ou lignes contradictoires : « hors format », jamais « appuyée ».
    """
    reasoning, found = "", set()
    for line in output.splitlines():
        key, _, value = line.partition(":")
        if _fold(key) == "raisonnement":
            reasoning = value.strip()
        elif _fold(key) == "verdict":
            found.add(VERDICTS.get(_fold(value), "hors format"))
    return (found.pop() if len(found) == 1 else "hors format"), reasoning


def ollama_judge_llm(model: str):
    """LLM du juge via Ollama (D-004), température 0 ; porte `model_name` et `model_version` (digest)."""
    import ollama

    def llm(prompt: str) -> str:
        return ollama.generate(model=model, prompt=prompt, options=dict(JUDGE_OPTIONS))["response"]

    llm.model_name = model
    llm.model_version = embedding_digest(model)  # digest du modèle installé, nommé « embedding » par héritage
    return llm


def judge_envelope(question: str, envelope: dict, passages: dict, llm) -> dict:
    """Juge chaque affirmation de l'enveloppe : `passages` associe `unit_id` -> texte complet."""
    verdicts = []
    for claim in envelope["affirmations"]:  # un refus n'a aucune affirmation : aucun verdict
        if not claim["citations"]:  # grille : pas d'appel, jamais « appuyée »
            verdicts.append({
                "texte": claim["texte"], "citations": [], "verdict": "sans citation",
                "raisonnement": "", "brut": None,
            })
            continue
        missing = [u for u in claim["citations"] if u not in passages]
        if missing:
            raise KeyError(f"passage cité absent : {', '.join(missing)} (affirmation « {claim['texte'][:60]} »)")
        cited = "\n\n".join(f"[{u}] {passages[u]}" for u in claim["citations"])
        raw = llm(PROMPT.format(question=question, affirmation=claim["texte"], passages=cited))
        verdict, reasoning = parse_output(raw)
        verdicts.append({
            "texte": claim["texte"], "citations": claim["citations"], "verdict": verdict,
            "raisonnement": reasoning, "brut": raw,
        })
    comptes = {c: sum(v["verdict"] == c for v in verdicts) for c in CATEGORIES}
    modele = {"nom": getattr(llm, "model_name", None), "version": getattr(llm, "model_version", None)}
    return {"grille": GRID_VERSION, "modele": modele, "options": dict(JUDGE_OPTIONS), "verdicts": verdicts, "comptes": comptes}


def agreement(a: list, b: list) -> dict:
    """Accord brut et kappa de Cohen entre deux séries d'étiquettes (humain contre juge).

    Rend `{"accord", "kappa", "n", "motif"}`. Si les deux séries n'ont qu'une seule classe
    identique (accord par hasard = 1), le kappa n'est pas défini : `None` et un `motif`.
    """
    if len(a) != len(b) or not a:
        raise ValueError(f"deux listes non vides de même longueur attendues ({len(a)} et {len(b)})")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    chance = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    if chance == 1:
        return {"accord": observed, "kappa": None, "n": n, "motif": "une seule classe identique des deux côtés : kappa non défini"}
    return {"accord": observed, "kappa": (observed - chance) / (1 - chance), "n": n, "motif": None}
