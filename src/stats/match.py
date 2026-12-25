"""Quelle série répond à la question ? Tout mot demandé doit être expliqué par elle (D-060).

Une série ne répond que si : chaque mot restant de la question est dans son libellé (ou dans un
synonyme de `synonymes.csv` qui la désigne), son nom principal est demandé, et ce qui la
distingue (prix constants, fonction, secteur…) est nommé.
"""
import csv
import functools
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# Mots outils : liste fermée. Un mot qui peut changer le sens d'une question n'y entre pas.
OUTILS = frozenset("""le la les l un une des du de d au aux a en dans pour
quel quelle quels quelles lequel laquelle qui que qu son sa ses leur leurs
est sont etait etaient ete ont avait avaient eu s t il elle ils elles
donne donnez donner montre montrez indique indiquez affiche affichez moi comptait valait vaut representaient valeur valeurs""".split())
# Mots de liaison : lus par une règle de liste ou de plage. Un libellé ne les explique pas, sauf dans
# son propre nom redit tel quel (« biens et services », « créances sur les autres secteurs »).
LINKS = frozenset("et ou sur par sans".split())
# Mots d'un libellé qui ne suffisent pas à nommer une série : le nom principal vient après.
GENERIC = ("taux nombre montant total encours cours moyen moyenne minimum maximum marginal global degre "
           "mensuel pondere").split()
# Ce qui distingue une série de détail : à nommer, sinon elle n'est pas proposée.
DETAILS = (r"fonction (.+)$", r"secteur (primaire|secondaire|tertiaire)\b", r"\b(non marchand|marchand)\b",
           r"base population (totale)", r"prix (constants)", r"\b(bilaterale|multilaterale)\b",
           r"\b(publique|public)\b(?! (bilaterale|multilaterale))", r"\b(privee)\b", r"\b(elargi)\b",
           r"dollar (canadien)", r"franc (suisse|guineen)", r"\bhors (dons)\b",
           # Lot 2 : sous-postes, branches, durées et catégories ; « actifs » ou « passifs » d'un stock.
           r"\bdont (.+?)(?: balance des paiements| agregats de monnaie)?$",
           r"\bbranche (.+?) centrale des risques$", r"\b(court|moyen|long) terme\b", r"\bhors (uemoa)\b",
           r"transactions courantes et (de capital)\b", r"^stock (?:d|de) (actifs|passifs)\b",
           r"^taux (?:d interet moyen|moyen de remuneration) (?:des )?(?:(?:credits|depots) )?"
           r"(?:aux|des|du|de duree|sur le|sur les|a|d) (.+?)(?: banques)? mensuel$",
           r"\b(autres) (?:credits|depots)\b",
           # « de services » seuls ne sont pas « de biens et services » : les deux sont à nommer.
           r"^(?:im|ex)portations de (biens) et services", r"^(?:im|ex)portations de biens et (services)")


def plain(text: str) -> str:
    """Minuscules, sans accents ; la ponctuation (apostrophes, traits d'union) devient une espace."""
    decomposed = unicodedata.normalize("NFD", text.lower().replace("œ", "oe"))
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in decomposed
                                                     if not unicodedata.combining(c))))


def norm(word: str) -> str:
    """Singulier et masculin approchés, par une règle simple (pas de racine à longueur fixe)."""
    if len(word) > 3 and word[-1] in "sx":
        word = word[:-1]
    for ending, replacement in (("que", "c"), ("elle", "el"), ("enne", "en"), ("onne", "on"), ("ette", "et"),
                                ("ive", "if")):
        if word.endswith(ending):
            return word[: -len(ending)] + replacement
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def content(text: str) -> set[str]:
    """Les mots porteurs d'un libellé ou d'un synonyme, normalisés."""
    return {norm(word) for word in plain(text).split() if word not in OUTILS}


@dataclass(frozen=True)
class Candidate:
    code: str
    libelle: str
    unite: str
    annees: tuple[int, int]
    mensuelle: bool
    jumelle: bool = False  # série mensuelle qui a une jumelle annuelle
    score: float = 0.0
    lot: int = 1  # lot de tableaux (tableaux.csv) : le premier lot reste prioritaire
    signe: str = ""  # « negatif » : écrite en négatif ; « convention » : le signe dépend d'une convention


def read_stats(stats_dir, sql: str, parameters=()) -> list[tuple]:
    """Lecture seule de stats.sqlite (requêtes écrites par le code, jamais par le LLM)."""
    path = Path(stats_dir).resolve() / "stats.sqlite"
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        return connection.execute(sql, parameters).fetchall()
    finally:
        connection.close()


def series(stats_dir) -> list[Candidate]:
    """Toutes les séries de la table stats, avec leur libellé, leur unité et leurs années."""
    path = Path(stats_dir).resolve() / "stats.sqlite"
    stamp = path.stat()
    # Relue seulement quand la base change : la question la consulte plusieurs fois.
    return list(_series(str(path.parent), stamp.st_mtime_ns, stamp.st_size))


@functools.lru_cache(maxsize=4)
def _series(stats_dir: str, modified: int, size: int) -> tuple[Candidate, ...]:
    rows = read_stats(stats_dir, "SELECT code, indicateur, unite, MIN(annee), MAX(annee), MAX(mois), "
                                 "MIN(valeur), MAX(valeur) FROM stats GROUP BY code ORDER BY code")
    annual = {row[0] for row in rows if not row[5]}
    labels = {plain(row[1]) for row in rows if not row[5]}
    later = _later_batches(stats_dir)
    return tuple(Candidate(code, label, unit, (first, last), bool(month), bool(month) and (
        code.replace("M0", "A0") in annual or plain(label).replace("mensuelle", "annuelle") in labels),
                           lot=2 if code in later else 1, signe=_signe(label, unit, low, high))
                 for code, label, unit, first, last, month, low, high in rows)


def _signe(label: str, unit: str, low: float, high: float) -> str:
    """Lu dans les valeurs. Un solde, un taux ou une variation a un signe qui se lit tel quel, de même
    une balance qui change de signe ; une « balance - Débit » toujours négative est un montant.
    La parenthèse du libellé (« balance des paiements ») n'est que le tableau d'origine."""
    named = plain(re.sub(r"\([^()]*\)", "", label))
    if low >= 0 or unit == "%" or re.search(r"\b(solde|taux|variation)", named):
        return ""
    if high <= 0:
        return "negatif"
    return "" if "balance" in named else "convention"


def _later_batches(stats_dir: str) -> set[str]:
    """Les codes qu'aucun tableau du premier lot ne publie ; aucun sans `tableaux.csv`."""
    tables = Path(stats_dir) / "tableaux.csv"
    if not tables.exists():
        return set()
    with tables.open(encoding="utf-8", newline="") as handle:
        first = {int(row["id"]) for row in csv.DictReader(handle) if row["lot"] == "1"}
    connection = sqlite3.connect(f"{(Path(stats_dir) / 'bceao.sqlite').as_uri()}?mode=ro", uri=True)
    try:
        links = connection.execute("SELECT indicateur, tableau FROM indicateur_tableau").fetchall()
    finally:
        connection.close()
    return {code for code, _ in links} - {code for code, table in links if table in first}


def synonyms(words: list[str], stats_dir) -> list[tuple[range, set[str]]]:
    """(mots de la question couverts par le terme, mots ajoutés) pour chaque synonyme trouvé.

    Un terme contenu dans un terme plus long est écarté : « indice des prix à la consommation » ne veut
    pas dire « prix à la consommation ».
    """
    normalized = [norm(word) for word in words]
    found = []
    with (Path(stats_dir) / "synonymes.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            term = [norm(word) for word in plain(row["terme"]).split()]
            found += [(range(start, start + len(term)), content(row["mots_ajoutes"]))
                      for start in range(len(normalized) - len(term) + 1)
                      if normalized[start:start + len(term)] == term]
    return [(span, added) for span, added in found if not any(
        other.start <= span.start and span.stop <= other.stop and len(other) > len(span) for other, _ in found)]


def asked(intent) -> set[str]:
    """Les mots d'indicateur demandés : ceux que rien n'a lus, et ceux des synonymes."""
    found = {norm(intent.mots[i]) for i in intent.libres}
    for _, added in intent.synonymes:
        found |= added
    return found


def _in_name(intent, i: int, label: str) -> bool:
    """Le mot de liaison i et ses deux voisins porteurs se suivent ainsi dans le libellé."""
    before = next((j for j in range(i - 1, -1, -1) if intent.mots[j] not in OUTILS), None)
    after = next((j for j in range(i + 1, len(intent.mots)) if intent.mots[j] not in OUTILS), None)
    if before not in intent.libres or after not in intent.libres:
        return False
    words = [norm(word) for word in plain(label).split() if word not in OUTILS]
    phrase = [norm(intent.mots[j]) for j in (before, i, after)]
    return any(words[k : k + 3] == phrase for k in range(len(words) - 2))


def _covering(label: str, said: set[str]) -> set[str]:
    """Les mots du libellé qui expliquent la question. Entre parenthèses, « base » seul ne suffit pas :
    « solde de base » ne désigne pas le solde « (base engagements) »."""
    words = content(re.sub(r"\([^()]*\)", " ", label))
    for group in map(content, re.findall(r"\(([^()]*)\)", label)):
        words |= group if len(group & said) >= 2 else group - {norm("base")}
    return words


def _explain(intent, serie: Candidate) -> tuple[set[int], set[str]]:
    """(positions des mots expliqués par la série, mots que la question demande pour elle)."""
    wanted = {norm(intent.mots[i]) for i in intent.libres}
    label = _covering(serie.libelle, wanted.union(*(added for _, added in intent.synonymes)))
    explained = {i for i in intent.libres if norm(intent.mots[i]) in label
                 and (intent.mots[i] not in LINKS or _in_name(intent, i, serie.libelle))}
    for span, added in intent.synonymes:
        if added <= label:
            explained |= set(span)
            wanted |= added
    return explained - intent.forces, wanted


def uncovered(intent, serie: Candidate) -> list[int]:
    """Positions des mots de la question que la série n'explique pas."""
    explained, _ = _explain(intent, serie)
    return [i for i in intent.libres if i not in explained]


def principal(label: str) -> str:
    """Le nom principal d'un libellé : son premier mot qui n'est ni outil ni générique."""
    generic = {norm(word) for word in GENERIC}
    return next((norm(word) for word in plain(label).split()
                 if word not in OUTILS and norm(word) not in generic), "")


def acronyms(label: str) -> set[str]:
    """« (PIB) », « (M2) » : le sigle nomme la série à lui seul."""
    return {norm(a.lower()) for a in re.findall(r"\(([A-Z][A-Z0-9]+)\)", label)}


def problems(intent, serie: Candidate) -> list[str]:
    """Pourquoi la série ne répond pas à la question ; liste vide si elle répond."""
    monthly = any(month for _, month in intent.periodes)
    balance = content(serie.libelle) & content("solde balance")
    if intent.excedent and not balance:
        return ["un excédent ne se lit que sur un solde"]
    misfits = []
    if intent.ratio_pib and not (serie.unite == "%" and "pib" in plain(serie.libelle)):
        misfits.append("pas un pourcentage du PIB")
    if intent.fcfa and "FCFA" not in serie.unite:
        misfits.append("pas en francs CFA")
    if intent.base_2008 and "constants" not in serie.libelle:  # la base 2008 est celle des prix constants
        misfits.append("base 2008 : pas une série à prix constants")
    if intent.designee:  # nommée par son libellé : restent l'unité et la fréquence
        if serie.code != intent.designee:
            return ["autre série que celle nommée"]
        return misfits + (["fréquence différente"] if monthly and not serie.mensuelle else [])
    found = [intent.mots[i] for i in uncovered(intent, serie)]
    _, wanted = _explain(intent, serie)
    if principal(serie.libelle) not in wanted and not acronyms(serie.libelle) & wanted:
        found.append("nom de la série non demandé")
    label = plain(serie.libelle)
    for pattern in DETAILS:
        if (detail := re.search(pattern, label)) and not content(detail[1]) & wanted:
            found.append(f"« {detail[1]} » non demandé")
    if monthly != serie.mensuelle and (monthly or serie.jumelle and "mensuel" not in map(norm, intent.mots)):
        found.append("fréquence différente")
    if not monthly and "glissement" in label and "glissement" not in wanted:
        found.append("« glissement » non demandé")
    return found + misfits
