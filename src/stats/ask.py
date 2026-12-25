"""Question en français sur les statistiques : lecture, requête, contrôles, réponse.

Usage : `python -m src.stats.ask "question" [--model M] [--no-llm] [--choix N]`

Question non comprise : des séries sont proposées sans chiffre (D-061) ; `--choix N` pose la
question proposée de ce numéro.

Le LLM n'écrit que la requête. Le texte de la réponse est composé ici, à partir des valeurs
relues dans la base par `control.py`.
"""
import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

from src.generation.answer import LLM_MODEL, _envelope, ollama_llm, require_llm_model
from src.retrieval.index import EMBEDDING_MODEL, ROOT, canonical_model, ollama_embed
from src.stats.control import codes_used, control, sign
from src.stats.download import STATS_DIR
from src.stats.execute import QueryRefused, run_query
from src.stats.link import MONTHS_WRITTEN, STATES, Intent, link, periods_for, preferred
from src.stats.match import asked, content, problems, series
from src.stats.propose import proposable, propose
from src.stats.screen import screen_question
from src.stats.validate import validate
from src.trace import git_state, trace_versions

TRACE_PATH = ROOT / "traces" / "chiffres.jsonl"
NNBSP = "\u202f"  # espace fine insécable : milliers et unités
OUT_OF_SCOPE = "HORS_PERIMETRE"
PROPOSING = ("question non comprise", "hors périmètre")  # refus « faute de série »
FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
WRITES = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum)\b|sqlite_", re.I)

INSTRUCTION = f"""Tu écris une requête SQLite sur l'unique table stats(pays, code, annee, mois, valeur, unite).
annee et mois sont des nombres ; mois vaut 0 pour une valeur annuelle. UEMOA est l'agrégat de l'Union, pas un pays.
Règles :
- recopie la condition code='…' d'une seule série de la liste, et filtre toujours annee ;
- rends les valeurs telles quelles, sans ROUND ni calcul, avec pays et annee ;
- pour comparer ou classer des pays : ORDER BY valeur puis LIMIT, avec pays <> 'UEMOA' pour « quel pays » ;
- AVG, SUM ou l'écart MAX(CASE WHEN …) - MAX(CASE WHEN …) seulement si la question le demande ;
- si aucune série de la liste ne répond à la question, réponds {OUT_OF_SCOPE}.
Réponds par la requête seule, sans explication.

Exemple 1. Question : valeur au Bénin en 2012 (code C1).
SELECT pays, annee, valeur FROM stats WHERE code='C1' AND pays='Bénin' AND annee=2012
Exemple 2. Question : les deux pays où la valeur était la plus basse en 2011 (code C2).
SELECT pays, annee, valeur FROM stats WHERE code='C2' AND pays<>'UEMOA' AND annee=2011 ORDER BY valeur ASC LIMIT 2
Exemple 3. Question : moyenne au Togo de 2010 à 2012 (code C3).
SELECT pays, AVG(valeur) AS valeur FROM stats WHERE code='C3' AND pays='Togo' AND annee BETWEEN 2010 AND 2012 GROUP BY pays"""


def build_prompt(question: str, intent: Intent) -> str:
    candidates = "\n".join(f"code='{c.code}' | {c.libelle} | {c.unite} | {c.annees[0]}-{c.annees[1]}"
                           + (" | mensuelle" if c.mensuelle else "")
                           + (" | écrite en négatif : le plus élevé est le plus bas" if c.signe == "negatif" else "")
                           for c in intent.candidats)
    return (f"{INSTRUCTION}\n\nSéries possibles (condition à recopier | libellé | unité | années) :\n{candidates}"
            f"\n\nQuestion : {question}\nRequête :")


def clean_sql(output: str) -> str:
    """Le bloc de code s'il y en a un, sans balises ni point-virgule final."""
    fenced = FENCE.search(output)
    return (fenced[1] if fenced else output).strip().rstrip(";").strip()


def _quoted(values) -> str:
    return ",".join("'" + v.replace("'", "''") + "'" for v in values)


def template_sql(intent: Intent, stats_dir) -> str:
    """Sans modèle (`--no-llm`) : le premier candidat et la requête tirée de la lecture de la question."""
    code, negative = intent.candidats[0].code, intent.candidats[0].signe == "negatif"
    periods = periods_for(intent, code, stats_dir)
    years = ",".join(str(year) for year in sorted({year for year, _ in periods})) or "0"
    where = f"WHERE code='{code}' AND pays IN ({_quoted(intent.pays)}) AND annee IN ({years})"
    if months := sorted({month for _, month in periods if month}):
        where += f" AND mois IN ({','.join(map(str, months))})"
    if intent.operation in ("moyenne", "somme"):
        function = "AVG" if intent.operation == "moyenne" else "SUM"
        return f"SELECT {function}(valeur) AS valeur FROM stats {where}"
    if intent.operation == "ecart":
        if len(periods) == 2:  # dernière période moins première
            cases = [f"annee={year}" + (f" AND mois={month}" if month else "") for year, month in periods[::-1]]
        else:
            cases = [f"pays={_quoted([name])}" for name in intent.pays]
        if negative:  # l'écart porte sur la grandeur
            cases.reverse()
        first, second = (f"MAX(CASE WHEN {case} THEN valeur END)" for case in cases)
        return f"SELECT {first} - {second} AS valeur FROM stats {where}"
    sql = f"SELECT pays, annee, {'mois, ' if months else ''}valeur FROM stats {where}"
    if intent.operation in ("extremum", "classement"):
        if sign(intent):
            sql += f" AND valeur {'<' if intent.deficit else '>'} 0"
        # Série écrite en négatif : la plus grande valeur est la plus basse de la source.
        order = {"desc": "asc", "asc": "desc"}[intent.sens] if negative else intent.sens
        sql += f" ORDER BY valeur {order.upper()} LIMIT {intent.n}"
    return sql


def _checked_query(sql: str, intent: Intent, stats_dir):
    """(résultat, None, False) ou (None, refus, réparable) : écriture, arbre, puis exécution."""
    if WRITES.search(sql):
        return None, QueryRefused("requête interdite", "seule la lecture de la table stats est permise"), False
    violations = validate(sql, allowed_codes={c.code for c in intent.candidats})
    if violations:
        message = " ; ".join(v.message for v in violations)
        level = violations[0].niveau
        # Une autre table ou une règle de politique (écriture, UNION, fonction) relève de la sécurité.
        repairable = level != "politique" and not message.startswith("table ")
        motif = "requête invalide" if repairable else "requête interdite"
        return None, QueryRefused(motif, message), repairable
    try:
        return run_query(Path(stats_dir) / "stats.sqlite", sql), None, False
    except QueryRefused as refusal:
        return None, refusal, refusal.motif == "requête invalide"


def french(value: float, decimals: int = 3) -> str:
    """Format français : virgule décimale, espace fine entre milliers, zéros inutiles retirés."""
    text = f"{value:,.{decimals}f}".rstrip("0").rstrip(".")
    return text.replace(",", NNBSP).replace(".", ",")


def _counted(label: str) -> str:
    """Ce que compte une série « Nombre de … » : « déposants », « points de service »."""
    found = re.match(r"Nombre (?:de |d')(.+?)(?= des | de la | en | recens|$)", label)
    return found[1] if found else ""


def _amount(value: float, unit: str, label: str, decimals: int = 3) -> str:
    suffix = _counted(label) if unit == "nombre" else unit
    return french(value, decimals) + (f"{NNBSP}{suffix}" if suffix else "")


def _period(year: int, month: int) -> str:
    return f"{MONTHS_WRITTEN[month - 1]} {year}" if month else str(year)


def _sources(code: str, stats_dir) -> list[dict]:
    path = Path(stats_dir).resolve() / "bceao.sqlite"
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT t.id, t.titre, t.date_extraction FROM indicateur_tableau i JOIN tableau t ON t.id = i.tableau "
            "WHERE i.indicateur = ? ORDER BY t.id", (code,)).fetchall()
    finally:
        connection.close()
    return [{"code": code, "tableau": table, "titre": title, "date_extraction": day} for table, title, day in rows]


def _other_readings(intent: Intent, serie, stats_dir) -> list[str]:
    """Ce que la question n'a pas permis de trancher : prix constants, second candidat proche."""
    if "valeur nominale" in serie.libelle:
        head = serie.libelle.split(", valeur nominale")[0]
        if twin := next((c for c in series(stats_dir) if c.libelle.startswith(f"{head}, à prix constants")), None):
            return [f"Autre lecture possible : « {twin.libelle} » ({twin.unite}). "
                    "Sans précision, c'est la valeur nominale qui est donnée."]
    # Le libellé dit plus que la question (« de base », « envers la Banque mondiale »…).
    others = [c for c in series(stats_dir) if c.code != serie.code and not problems(intent, c)]
    if others and not intent.designee and content(serie.libelle) - asked(intent):
        other = preferred(intent, others)[0]
        return [f"Autre lecture possible : « {other.libelle} » ({other.unite}). "
                "La question ne précise pas tout ce que porte le libellé retenu."]
    close = intent.candidats[:2]
    if intent.coude_a_coude and serie.code in [c.code for c in close]:
        other = next(c for c in close if c.code != serie.code)
        return [f"Autre lecture possible : « {other.libelle} » ({other.unite}). "
                "Précisez si c'est celle que vous voulez."]
    return []


def compose(intent: Intent, checked, stats_dir) -> tuple[str, dict, list[dict]]:
    """(texte, résultat structuré, sources) à partir des seules valeurs vérifiées."""
    serie, cells = checked.serie, checked.cells

    def line(cell):
        return f"{cell[0]}, {_period(cell[1], cell[2])} : {_amount(cell[3], serie.unite, serie.libelle)}"

    order = "la plus élevée" if intent.sens == "desc" else "la plus faible"
    among = "les huit États" if intent.pays == STATES else " et ".join(intent.pays)
    if sign(intent):
        among += f" (seulement ceux en {'déficit' if intent.deficit else 'excédent'})"
    lines = [f"{serie.libelle}."]
    if intent.defaut:
        lines.append("Aucun pays nommé : valeur de l'Union (UEMOA).")
    if intent.deficit:
        lines.append("Déficit lu comme un solde négatif : plus le solde est bas, plus le déficit est élevé.")
    if serie.signe == "negatif":
        lines.append("La source écrit cette série en négatif : la comparaison porte sur la grandeur.")
    if serie.signe == "convention" and any(cell[3] < 0 for cell in cells):
        of = "la balance des paiements" if "(balance des paiements)" in serie.libelle else "signe de la source"
        lines.append(f"Valeur négative dans la source : le sens dépend de la convention de {of}.")
    unit, values = serie.unite, [cell[3] for cell in cells]
    if checked.calcul:
        values = [checked.total]
        if checked.calcul == "écart" and unit == "%":
            unit = "points de pourcentage"  # l'écart seulement : les valeurs de départ restent en %
        name = {"moyenne": "moyenne simple", "somme": "somme", "écart": "écart"}[checked.calcul]
        plus = "+" if checked.calcul == "écart" and checked.total > 0 else ""
        lines.append(f"Valeur calculée ({name}) : {plus}{_amount(checked.total, unit, serie.libelle, 4)}.")
        lines.append("Valeur non publiée telle quelle, calculée à partir de :")
        lines += [f"- {line(cell)}" for cell in cells]
    elif intent.operation == "classement":
        lines.append(f"Classement parmi {among}, à partir de la valeur {order} :")
        lines += [f"{rank}. {line(cell)}" for rank, cell in enumerate(cells, 1)]
    elif intent.operation == "extremum":
        scope = f"parmi {among}" if len(intent.pays) > 1 else "sur les périodes demandées"
        lines.append(f"Valeur {order} {scope} : {line(cells[0])}.")
    elif len(cells) == 1:
        lines.append(f"{line(cells[0])}.")
    else:
        lines += [f"- {line(cell)}" for cell in cells]
    sources = _sources(serie.code, stats_dir)
    # Les titres des tableaux 36 et 37 semblent inversés dans la source : ils sont cités comme tels.
    tables = ", ".join(f"tableau {s['tableau']} « {s['titre']} »"
                       + (" (titre de la source)" if s["tableau"] in (36, 37) else "") for s in sources)
    extracted = date.fromisoformat(max(s["date_extraction"] for s in sources)).strftime("%d/%m/%Y")
    lines.append(f"Source : BCEAO, base EDEN, {tables}, extrait le {extracted}.")
    lines += _other_readings(intent, serie, stats_dir)
    # Les périodes des valeurs retenues : pour un maximum sur plusieurs années, l'année gagnante.
    periods = sorted({(cell[1], cell[2]) for cell in cells})
    result = {"code": serie.code, "libelle": serie.libelle, "unite": unit, "calcul": checked.calcul,
              "pays": list(dict.fromkeys(cell[0] for cell in cells)), "valeurs": values,
              "periodes": [f"{year}-{month:02d}" if month else str(year) for year, month in periods]}
    return "\n".join(lines), result, sources


def _git_versions() -> dict:
    try:
        commit, dirty = git_state(ROOT)
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty}


def ask(question: str, llm, stats_dir=STATS_DIR, embed=None) -> dict:
    """La trace complète, réponse comprise (`trace["enveloppe"]`). `llm=None` : sans modèle."""
    start = time.perf_counter()
    state = {"prompt": None, "sortie_llm": None, "essais": [], "sql": None, "lignes": [], "resultat": None}
    texte, sources, refusal, intent = "", [], None, None
    try:
        if reason := screen_question(question):
            raise QueryRefused("requête interdite", reason)
        intent = link(question, stats_dir)
        if intent.refus:
            raise QueryRefused(intent.refus, " ; ".join(intent.raisons))
        if not (intent.periodes or intent.depuis or intent.derniere):
            raise QueryRefused("donnée absente", "précisez l'année, ou demandez la dernière année disponible")
        result = _query(question, intent, llm, stats_dir, state)
        checked = control(intent, codes_used(state["sql"]), result, stats_dir)
        texte, state["resultat"], sources = compose(intent, checked, stats_dir)
    except QueryRefused as error:
        refusal = error
    envelope = _envelope(refus=refusal and refusal.motif, texte=texte, sources=sources)
    # Un refus ne porte aucune valeur : les lignes rendues ne restent que dans le diagnostic de la trace.
    envelope.update(module="chiffres", sql=state["sql"], lignes=[] if refusal else state["lignes"],
                    resultat=state["resultat"])
    if refusal:
        envelope["verification"]["avertissements"] = [refusal.detail]
    envelope["proposable"] = bool(refusal and refusal.motif in PROPOSING and intent and proposable(intent))
    found = propose(question, embed, stats_dir) if envelope["proposable"] else []
    envelope["propositions"] = [asdict(p) for p in found]
    envelope["non_repris"] = intent.non_repris if found else []
    base = Path(stats_dir) / "stats.sqlite"
    return {
        "schema_version": 2, "trace_id": envelope["trace_id"], "question": question,
        "versions": trace_versions(
            **_git_versions(), base_sha=hashlib.sha256(base.read_bytes()).hexdigest(),
            llm_model=getattr(llm, "model_name", None),
            prompt_sha=hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest()),
        "lecture": intent and {"pays": intent.pays, "periodes": intent.periodes, "operation": intent.operation,
                               "candidats": [c.code for c in intent.candidats], "non_compris": intent.non_compris},
        "stages": [{"name": "chiffres", "duration_ms": (time.perf_counter() - start) * 1000}],
        "prompt": state["prompt"], "sortie_llm": state["sortie_llm"], "essais": state["essais"],
        "refus": envelope["refus"], "verification": envelope["verification"], "enveloppe": envelope,
        "retour": None, "diagnostic": {"lignes": state["lignes"]} if refusal else None,
    }


def _query(question, intent, llm, stats_dir, state):
    """Écrit la requête et l'exécute ; un seul nouvel essai, pour une erreur réparable."""
    prompt = None if llm is None else build_prompt(question, intent)
    state["prompt"] = prompt
    for attempt in (1, 2):
        if llm is None:
            sql = template_sql(intent, stats_dir)
        else:
            state["sortie_llm"] = output = llm(prompt)
            if OUT_OF_SCOPE in output.upper():
                raise QueryRefused("hors périmètre", "aucun indicateur chargé ne répond à la question")
            sql = clean_sql(output)
        state["sql"] = sql
        result, refusal, repairable = _checked_query(sql, intent, stats_dir)
        state["essais"].append({"sql": sql, "refus": refusal and str(refusal)})
        if result:
            state["lignes"] = [dict(zip(result.columns, row)) for row in result.rows]
            return result
        if not (repairable and llm and attempt == 1):
            raise refusal
        prompt = (f"{prompt}\n{sql}\n\nCette requête est refusée : {refusal.detail}\n"
                  "Écris la requête corrigée, seule.\nRequête :")


def format_answer(envelope: dict) -> str:
    """Le texte affiché ; un refus donne son motif et son détail, et la requête s'il y en a une."""
    if not envelope["refus"]["oui"]:
        return f"{envelope['texte']}\n\nRequête : {envelope['sql']}"
    details = envelope["verification"]["avertissements"]
    if proposals := envelope["propositions"]:  # la liste numérotée remplace les « séries proches »
        details = [detail.split("\nSéries proches :")[0] for detail in details]
    lines = [f"Refus : {envelope['refus']['motif']}", *details]
    if proposals:
        if words := envelope["non_repris"]:
            lines.append("Non repris : " + ", ".join(f"« {word} »" for word in words))
        lines.append("Vouliez-vous demander l'une de ces questions ? Relancez avec --choix N.")
        lines += [f"{number}. {p['question']}" for number, p in enumerate(proposals, 1)]
    if envelope["sql"]:
        lines.append(f"Requête : {envelope['sql']}")
    return "\n".join(lines)


def _shown(path: Path, question: str) -> dict | None:
    """La dernière trace qui a montré des propositions pour cette question, mot pour mot."""
    if not path.exists():
        return None
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        trace = json.loads(line)
        if trace.get("question") == question and trace.get("enveloppe", {}).get("propositions"):
            return trace
    return None


def _append(path: Path, trace: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(trace, ensure_ascii=False) + "\n")


def main(argv=None, llm=None, stats_dir=STATS_DIR, trace_path=None, embed=None) -> None:
    parser = argparse.ArgumentParser(description="Répond à une question sur les statistiques de la BCEAO.")
    parser.add_argument("question", help="la question, entre guillemets")
    parser.add_argument("--model", type=canonical_model, default=LLM_MODEL, help="modèle local (Ollama)")
    parser.add_argument("--no-llm", action="store_true", help="sans modèle : requête tirée de la question")
    parser.add_argument("--choix", type=int, metavar="N", help="pose la question proposée de numéro N")
    args = parser.parse_args(argv)
    embed = embed or ollama_embed(EMBEDDING_MODEL)  # appelé seulement pour proposer des séries
    if args.no_llm:
        llm = None
    elif llm is None:
        require_llm_model(args.model)
        llm = ollama_llm(args.model)
    path = Path(trace_path or TRACE_PATH)
    if args.choix is None:
        trace = ask(args.question, llm, stats_dir, embed)
    else:
        # La liste montrée fait foi : elle est reprise telle quelle, jamais recalculée.
        if not (listed := _shown(path, args.question)):
            listed = ask(args.question, llm, stats_dir, embed)
            _append(path, listed)
        proposals = listed["enveloppe"]["propositions"]
        if not 1 <= args.choix <= len(proposals):
            parser.error(f"--choix {args.choix} : {len(proposals)} proposition(s) pour cette question")
        chosen = proposals[args.choix - 1]["question"]
        print(f"Question choisie : {chosen}")
        trace = ask(chosen, llm, stats_dir, embed)
        trace["choix"] = {"question_initiale": args.question, "numero": args.choix,
                          "trace_id_liste": listed["trace_id"]}
    print(format_answer(trace["enveloppe"]))
    _append(path, trace)


if __name__ == "__main__":
    main()
