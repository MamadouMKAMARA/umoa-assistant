"""Lecture de la question par le code : chaque mot est attribué à une règle, ou la question est refusée (D-060).

Aucun modèle. Les règles consomment les pays, les périodes et l'opération ; les mots restants
doivent tous être expliqués par la série choisie (`match.py`). Le contrôle des données
(`control.py`) refait ensuite le calcul depuis cette lecture.
"""
import csv
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.retrieval.bm25 import BM25Index
from src.stats.match import (OUTILS, Candidate, acronyms, asked, content, norm, plain, principal, problems, read_stats,
                             series, synonyms, uncovered)

UNION = "UEMOA"
# Nom affiché -> façons de le dire, après `plain` (minuscules, sans accents ni ponctuation).
ALIASES = {
    "Bénin": r"benin(ois\w*)?",
    "Burkina Faso": r"burkina( faso)?|burkinabe\w*",
    "Côte d'Ivoire": r"cote d ivoire|ivoirien\w*",
    "Guinée-Bissau": r"guinee bissau|bissau guineen\w*",
    "Mali": r"mali(en|ens|enne|ennes)?",
    "Niger": r"niger|nigerien\w*",
    "Sénégal": r"senegal(ais\w*)?",
    "Togo": r"togo(lais\w*)?",
    UNION: r"(zone )?(uemoa|umoa)|union( (economique et )?monetaire( ouest africaine)?)?(?! europeenne)",
}
STATES = [name for name in ALIASES if name != UNION]
# Devises couvertes : leur adjectif ne désigne pas un pays interrogé.
CURRENCIES = (r"cedi( ghaneen)?|naira( (nigerian|du nigeria|nigeria))?|dalasi( gambien)?|"
              r"dollar (americain|canadien)|franc (suisse|guineen)|yuan( chinois)?|roupie( indienne)?|"
              r"yen( japonais)?")
OUTSIDE = (r"ghana\w*|ghaneen\w*|nigeria\w*|guinee|guineen\w*|conakry|cameroun\w*|gabon\w*|tchad\w*|"
           r"congo\w*|centrafri\w*|cap vert\w*|gambie\w*|mauritani\w*|maroc\w*|algeri\w*|tunisi\w*|"
           r"liberia\w*|sierra leone|france|francais\w*|etats unis|americain\w*|chine|chinois\w*|inde|"
           r"indien\w*|japon\w*|suisse|canada|canadien\w*|royaume uni|britannique\w*|europe\w*|"
           r"zone euro|cedeao|cemac|afrique du sud|kenya\w*|rwanda\w*")
NUMBERS = {"deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8}
NUMBER = rf"({'|'.join(NUMBERS)}|[2-8])"
# « quel est le pays », « quels sont les trois pays », « les pays », « chaque État »…
WHICH = (rf"(?:quels?|quelles?)(?: (?:est|sont|etait|etaient|a ete|ont ete))?(?: (?:le|la|les|l))?"
         rf"(?: {NUMBER})?(?: premiers)? (?:pays|etats?)|(?:tous )?les (?:{NUMBER} )?(?:premiers )?"
         r"(?:pays|etats)(?: membres)?|(?:tous les|chaque|par) (?:pays|etats?)")
MONTHS = ["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout", "septembre",
          "octobre", "novembre", "decembre"]
MONTHS_WRITTEN = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()
MONTH = rf"({'|'.join(MONTHS)})"
YEAR = r"((?:19|20)\d\d)"
TO = r"(?:a|au|jusqu en|jusqu a)"
LAST = (r"(?:la |le )?(?:derniere? (?:annee|valeur|donnee)s?(?: connue| disponible)?|"
        r"dernier chiffre(?: disponible)?|la plus recente)")
SPREAD = r"de combien(?: de points(?: de pourcentage)?)?|ecarts?|differences?"
CHANGE = r"progresse|augmente|baisse|diminue|varie|recule|evolue"
SUPERLATIVE = (r"(?:(le|la|les) )?(plus|moins) (?:(eleve\w*|forte?s?|haute?s?|grande?s?|importante?s?|riches?|"
               r"faibles?|basse?s?|bas|petite?s?|pauvres?)|de?\b)|(?:le|au) (maximum|minimum)")
LOW = r"faible|bas|petit|pauvre"
# Un de ces mots devant un pays ou une période en change le sens : aucun libellé ne peut l'expliquer.
REVERSING = {"sauf", "hors", "sans", "excepte", "depuis", "avant", "apres", "jusqu"}
# Comparatif : « que » désigne alors un second terme que les règles ne savent pas lire.
COMPARATIVE = r"plus|moins|autant|aussi|davantage|meme|superieur\w*|inferieur\w*"
# Entre deux pays d'une liste : « et » ou « ou » (ou une virgule), avec articles et prépositions seulement.
BETWEEN_PLACES = {"et", "ou", "au", "a", "aux", "de", "du", "des", "d", "le", "la", "les", "l", "en"}
# Exclusion, borne ou découpage que la question reformulée perdrait : aucune proposition.
NOT_CARRIED = {"sauf", "hors", "sans", "excepte", "avant", "apres", "jusqu", "semestre", "semestres",
               "trimestre", "trimestres"}
# Calcul que le code ne sait pas refaire, même si une série porte l'un de ces mots (« Variation de stocks »).
UNKNOWN = r"taux de variation"
# Notions dont aucune série n'est chargée (spec de la phase 4 : le taux fixé n'est pas dans EDEN ici).
NOT_LOADED = r"taux directeurs?"
MAX_CANDIDATES = 8
CLOSE = 0.85  # le second candidat est « au coude à coude » à partir de cette part du score du premier


@dataclass
class Intent:
    pays: list[str] = field(default_factory=list)
    periodes: list[tuple[int, int]] = field(default_factory=list)  # (année, mois) ; mois 0 : annuel
    operation: str = "valeur"
    n: int = 0  # lignes attendues d'un extremum ou d'un classement
    sens: str = ""  # « desc » ou « asc »
    depuis: int | None = None
    derniere: bool = False
    candidats: list[Candidate] = field(default_factory=list)
    coude_a_coude: bool = False  # deux premiers candidats trop proches pour trancher
    refus: str | None = None  # motif fermé quand la question s'arrête ici
    raisons: list[str] = field(default_factory=list)
    non_compris: list[str] = field(default_factory=list)
    non_repris: list[str] = field(default_factory=list)  # les mêmes mots, tels qu'écrits
    ambigu: str | None = None  # demande croisée ou relation entre deux lieux : aucune lecture sûre
    comparaison: bool = False  # « que » suivi d'un second terme de comparaison
    defaut: bool = False  # aucun pays nommé : l'Union est supposée
    reste: str = ""  # la question sans ses pays ni ses périodes (propositions)
    designee: str | None = None  # code de la série nommée par son libellé exact
    sans_proposition: bool = False  # lieu hors zone ou donnée non chargée
    deficit: bool = False  # « déficit » : la base donne un solde, de signe opposé
    excedent: bool = False  # « excédent » : seuls les soldes positifs en sont
    base_2008: bool = False  # « base 2008 » : demande une série à prix constants
    ratio_pib: bool = False
    fcfa: bool = False
    # Ce que `match.py` doit expliquer : les mots, ceux qu'aucune règle n'a lus, les synonymes.
    mots: list[str] = field(default_factory=list)
    libres: list[int] = field(default_factory=list)
    forces: set[int] = field(default_factory=set)
    synonymes: list = field(default_factory=list)


class Words:
    """La question mot à mot ; `lu[i]` dit quelle règle a consommé le mot i."""

    def __init__(self, question: str):
        question = re.sub(rf"\b{YEAR}\s*[-–]\s*{YEAR}\b", r"de \1 a \2", question).replace("%", " pourcent ")
        found = [m for m in re.finditer(r"[^\W_]+", question) if plain(m[0])]
        self.originals = [m[0] for m in found]
        # Ponctuation écrite avant chaque mot (virgule d'une liste).
        self.before = [question[previous.end() if previous else 0 : m.start()]
                       for previous, m in zip([None, *found], found)]
        self.words = [plain(word) for word in self.originals]
        self.text = " ".join(self.words)
        self.lu: list[str | None] = [None] * len(self.words)

    def span(self, match, group=0) -> range:
        start = self.text[: match.start(group)].count(" ")
        return range(start, start + len(match[group].split()))

    def find(self, pattern: str):
        """Les occurrences de `pattern` dont aucun mot n'a déjà été lu."""
        return [match for match in re.finditer(rf"\b(?:{pattern})\b", self.text)
                if not any(self.lu[i] for i in self.span(match))]

    def take(self, matches, kind: str, group=0):
        for match in matches:
            for i in self.span(match, group):
                self.lu[i] = kind
        return matches

    def neighbour(self, i: int, step: int) -> str | None:
        """La règle du mot porteur voisin (les mots outils sont sautés)."""
        i += step
        while 0 <= i < len(self.words) and self.words[i] in OUTILS and not self.lu[i]:
            i += step
        return self.lu[i] if 0 <= i < len(self.words) else None


def _periods(words: Words, intent: Intent) -> None:
    words.take(words.find(r"(?:(?<=constants )(?:de )?|base )(?:100 )?(?:base )?2008"), "base")
    bounds_only = bool(words.find(SPREAD))
    mentions = words.find(rf"(?:fin )?{MONTH}(?: {YEAR})?")
    if mentions:
        _months(words, intent, mentions, bounds_only)
        return
    years = []
    ranged = rf"(?:(?:de|entre|depuis|sur la periode(?: de)?|sur(?: de)?) )?(?:l annee )?{YEAR} {TO} (?:l annee )?{YEAR}"
    for pattern in (ranged, rf"entre {YEAR} et {YEAR}"):
        for match in words.take(words.find(pattern), "periode"):
            first, last = sorted((int(match[1]), int(match[2])))
            years += [first, last] if bounds_only else range(first, last + 1)
    if not years and (since := words.take(words.find(rf"depuis (?:l annee )?{YEAR}"), "periode")):
        intent.depuis = int(since[0][1])
        return
    years += [int(match[1]) for match in words.take(words.find(rf"(?:l annee |sur )?{YEAR}"), "periode")]
    intent.periodes = [(year, 0) for year in sorted(set(years))]
    if not years:
        intent.derniere = bool(words.take(words.find(LAST), "periode"))


def _months(words: Words, intent: Intent, mentions, bounds_only: bool) -> None:
    """Un mois sans année prend celle du mois suivant, ou la seule année de la question."""
    lone = words.find(YEAR)
    only = int(lone[0][1]) if len(lone) == 1 and len(mentions) == 1 else None
    ranged = len(mentions) == 2 and re.search(
        rf"\b(?:de {MONTH}(?: {YEAR})? {TO}|entre {MONTH}(?: {YEAR})? et) {MONTH}\b", words.text)
    year, dated = None, []
    for match in reversed(mentions):
        month, written = MONTHS.index(match[1]) + 1, match[2]
        year = int(written) if written else year or only
        if year is None:
            return  # le mois reste non lu : la question sera refusée
        dated.insert(0, (year, month))
    words.take(mentions, "periode")
    if only and not mentions[0][2]:
        words.take(lone, "periode")
    if ranged and not bounds_only:
        first, last = sorted(year * 12 + month - 1 for year, month in dated)
        dated = [(index // 12, index % 12 + 1) for index in range(first, last + 1)]
    intent.periodes = sorted(set(dated))


def _places(words: Words, intent: Intent) -> int:
    """Les pays de la question ; rend le nombre demandé (« les trois pays ») ou 0."""
    which = words.find(WHICH)
    number = 0
    for match in which:
        words.take([match], "pays")
        for group in (1, 2):
            if match[group]:
                number = NUMBERS.get(match[group]) or int(match[group])
                words.lu[words.span(match, group)[0]] = None  # à lire par le classement
    found = sorted(((words.span(match), name) for name, pattern in ALIASES.items()
                    for match in words.take(words.find(pattern), "pays")), key=lambda item: item[0].start)
    _check_places(words, intent, found, bool(which))
    named = list(dict.fromkeys(name for _, name in found))
    states = [name for name in named if name != UNION]
    if which:
        intent.pays = states or list(STATES)
    else:
        intent.pays = named or [UNION]
        intent.defaut = not named
    for i, word in enumerate(words.words):
        if word == "economie" and words.neighbour(i, 1) == "pays":  # « l'économie malienne »
            words.lu[i] = "pays"
    return number


def _check_places(words: Words, intent: Intent, named: list[tuple[range, str]], which: bool) -> None:
    """Deux pays ne forment une liste que reliés par « et », « ou » ou une virgule."""
    # « les pays de l'UEMOA » : l'Union désigne l'ensemble des États, pas un élément de la liste.
    spans = [span for span, name in named if not (which and name == UNION)]
    for left, right in zip(spans, spans[1:]):
        gap = words.words[left.stop : right.start]
        comma = any("," in words.before[i] for i in range(left.stop, right.start + 1))
        colon = any(":" in words.before[i] for i in range(left.stop, right.start + 1))
        listed = comma or "et" in gap or "ou" in gap
        if colon or not listed or set(gap) - BETWEEN_PLACES:
            intent.ambigu = "deux pays qui ne forment pas une liste (reliez-les par « et », « ou » ou une virgule)"


def _check_crossed(words: Words, intent: Intent) -> None:
    """Pays, période, pays, période : on ne sait pas quelle année va avec quel pays."""
    kinds = [kind for kind in words.lu if kind in ("pays", "periode")]
    if sum(kind != previous for previous, kind in zip([None, *kinds], kinds)) >= 4:
        intent.ambigu = "années et pays alternent : posez une question par couple pays et année"


def _link_words(words: Words) -> None:
    """« et », « ou », « entre » entre deux pays ou deux périodes sont lus avec eux."""
    for i, word in enumerate(words.words):
        if words.lu[i]:
            continue
        after = words.neighbour(i, 1)
        if word == "entre" and after in ("pays", "periode") or word in ("et", "ou") and after in (
                "pays", "periode") and words.neighbour(i, -1) == after:
            words.lu[i] = "lien"


def _operation(words: Words, intent: Intent, number: int) -> None:
    """Une opération n'est lue que si les données demandées la permettent ; sinon ses mots restent."""
    superlative = words.find(SUPERLATIVE)[:1]
    if superlative and intent.defaut and (intent.derniere or len(intent.periodes) == 1):
        intent.pays, intent.defaut = list(STATES), False  # « les plus élevées en 2022 » : entre les États
    states = len(intent.pays)
    times = 2 if intent.depuis else 1 if intent.derniere else len(intent.periodes)
    several = states * times > 1
    order = "desc"
    if superlative:
        _, way, adjective, extreme = superlative[0].groups()
        low = bool(adjective and re.match(LOW, adjective))
        order = "asc" if extreme == "minimum" or way and low != (way == "moins") else "desc"
    ranking = words.find(r"classez?|classement")
    spread = words.find(SPREAD)
    total = words.find(r"cumule?e?s?|cumul|somme|au total")
    mean = words.find(r"moyenne (?:simple|arithmetique)|la moyenne (?=des|sur|de)|en moyenne (?=sur|entre|de|depuis)|"
                      r"(?<![a-z0-9] )en moyenne(?! annuelle)")
    plural = any(word in ("quels", "quelles") for word in words.words)
    if ranking or superlative and states > 1 and (number or plural and states == len(STATES)):
        intent.operation, intent.sens, intent.n = "classement", order, number or states
        words.take(ranking, "operation")
        words.take(superlative, "operation")
        words.take(words.find(rf"{NUMBER}|premiers|selon"), "operation")
    elif spread and sorted((states, len(intent.periodes))) == [1, 2]:
        intent.operation = "ecart"
        words.take(spread, "operation")
        words.take(words.find(CHANGE), "operation")
    elif total and several:
        intent.operation = "somme"
        words.take(total, "operation")
    elif mean and several:
        intent.operation = "moyenne"
        words.take(mean, "operation")
    elif superlative and several:
        intent.operation, intent.sens, intent.n = "extremum", order, 1
        words.take(superlative, "operation")
    elif several:
        intent.operation = "liste"
        words.take(words.find(r"comment|evolue|evolution|annee par annee|par annee"),
                   "operation")


def _asks(words: Words, i: int) -> bool:
    """« est-ce que », « qu'est-ce que », « que valait » : « que » pose la question, sans comparer."""
    before, after = words.words[max(i - 2, 0) : i], words.words[i + 1 : i + 4]
    return before == ["est", "ce"] or after == ["est", "ce", "que"] or bool(after) and after[0].startswith("va")


def _read(words: Words, intent: Intent) -> None:
    """Applique les règles dans l'ordre : ce qu'aucune ne lit reste à expliquer par la série."""
    words.take(words.find(r"(?:selon|d apres) la bceao"), "source")
    words.take(words.find(r"(?<=naira )(?:du )?nigerian?"), "devise")
    intent.fcfa = bool(words.take(words.find(r"en (?:francs? cfa|f cfa|fcfa)"), "unite"))
    intent.ratio_pib = bool(words.take(words.find(r"(?:en )?(?:pourcentage|pourcent|proportion) du(?= pib)"), "unite"))
    _periods(words, intent)
    intent.base_2008 = "base" in words.lu
    number = _places(words, intent)
    _link_words(words)
    _check_crossed(words, intent)
    words.take(words.find(r"(?<!de )combien|s (?:est )?elev\w*|se (?:sont |montent |montaient )?elev\w*|"
                          r"(?:qu )?est ce qu(?:e)?|quel montant"), "question")
    words.take(words.find(r"au titre(?= de| des| du)"), "question")
    _operation(words, intent, number)
    # « compare » introduit une liste de pays ou de périodes ; sans liste, le mot reste à expliquer.
    if len(intent.pays) > 1 or len(intent.periodes) > 1:
        words.take(words.find(r"compare[rz]?"), "operation")
    intent.deficit = bool({"deficit", "deficits"} & set(words.words))
    # « excédent » désigne le signe d'un solde : lu ici, et réservé aux soldes (`match.problems`).
    intent.excedent = bool(words.take(words.find(r"(?:en )?excedents?(?:aire)?s?"), "signe"))
    if intent.deficit and intent.excedent:
        intent.ambigu = "déficit et excédent dans la même question"
    if intent.deficit and intent.sens:
        intent.sens = "asc" if intent.sens == "desc" else "desc"

    intent.mots = words.words
    intent.reste = " ".join(w for w, lu in zip(words.originals, words.lu) if lu not in ("pays", "periode", "lien"))
    intent.libres = [i for i, word in enumerate(words.words) if not words.lu[i] and word not in OUTILS]
    for i in intent.libres:
        word = words.words[i]
        if (re.fullmatch(rf"{YEAR}|{MONTH}", word)
                or word in REVERSING and words.neighbour(i, 1) in ("pays", "periode")
                or word == "deficit" and intent.operation == "ecart"):
            intent.forces.add(i)
    if re.search(rf"\b({COMPARATIVE})\b", words.text):
        compared = [i for i, word in enumerate(words.words) if word in ("que", "qu") and not _asks(words, i)]
        intent.libres = sorted({*intent.libres, *compared})
        intent.forces.update(compared)
    intent.comparaison = any(i and words.words[i] in ("que", "qu") and not _asks(words, i)
                             for i in range(len(words.words)))
    # Aucune série n'est publiée en devise étrangère.
    for match in words.find(r"en (?:dollars?|euros?|usd)"):
        foreign = words.span(match)[1]
        intent.libres = sorted({*intent.libres, foreign})
        intent.forces.add(foreign)
    for match in words.find(UNKNOWN):
        intent.forces.update(i for i in words.span(match) if words.words[i] == "variation")
    # Comparer l'agrégat à ses membres est permis ; les additionner ou les classer ensemble, non.
    if UNION in intent.pays and len(intent.pays) > 1 and intent.operation in ("somme", "moyenne", "classement"):
        mixed = [i for i, word in enumerate(words.words) if word in ("uemoa", "umoa", "union")]
        intent.libres += mixed
        intent.forces.update(mixed)


def periods_for(intent: Intent, code: str, stats_dir) -> list[tuple[int, int]]:
    """Les périodes de la question pour une série ; « depuis » et « dernière année » lus dans la base."""
    if intent.periodes or not (intent.depuis or intent.derniere):
        return intent.periodes
    marks = ",".join("?" * len(intent.pays))
    rows = read_stats(stats_dir, f"SELECT annee, mois, COUNT(DISTINCT pays) FROM stats WHERE code = ? "
                                 f"AND pays IN ({marks}) GROUP BY annee, mois ORDER BY annee, mois",
                      (code, *intent.pays))
    if intent.depuis:
        return [(year, month) for year, month, _ in rows if year >= intent.depuis]
    complete = [(year, month) for year, month, count in rows if count == len(intent.pays)]
    return (complete or [row[:2] for row in rows])[-1:]


def preferred(intent: Intent, found: list[Candidate]) -> list[Candidate]:
    """À couverture égale : le libellé demandé en entier, puis le premier lot, « global » ou « total »,
    le plus court."""
    wanted = asked(intent)

    def key(serie):
        label = content(serie.libelle)
        return (-len(wanted & label), bool(label - wanted), serie.lot, not label & content("global total"),
                len(serie.libelle))

    return sorted(found, key=key)


def ranked(found: list[Candidate], query: set[str], k: int) -> list[Candidate]:
    index = BM25Index([{"texte": " ".join(sorted(content(c.libelle))), "serie": c} for c in found])
    return [replace(hit["serie"], score=hit["score"]) for hit in index.search(" ".join(sorted(query)), k)]


def _not_understood(words: Words, intent: Intent, pool: list[Candidate]) -> None:
    """Aucune série n'explique toute la question : nommer les mots et proposer 3 séries proches."""
    close = ranked([c for c in pool if not c.mensuelle or not c.jumelle], asked(intent), MAX_CANDIDATES)

    def distance(serie):
        names = {principal(serie.libelle)} | acronyms(serie.libelle)
        where = next((i for i in intent.libres if norm(intent.mots[i]) in names), len(intent.mots))
        return len(uncovered(intent, serie)), where

    best = min(close, key=distance, default=None)
    unknown = uncovered(intent, best) if best else intent.libres
    unknown = sorted(set(unknown) | intent.forces)
    intent.non_compris = [intent.mots[i] for i in unknown]
    intent.non_repris = [words.originals[i] for i in unknown]
    # Presque rien n'est reconnu : la question ne porte pas sur les séries chargées.
    scope = intent.libres and 3 * (len(intent.libres) - len(unknown)) < len(intent.libres)
    intent.refus = "hors périmètre" if scope else "question non comprise"
    named = ", ".join(f"« {words.originals[i]} »" for i in unknown)
    reason = (f"mots non compris : {named}" if named
              else "aucune série ne correspond exactement : nommez l'indicateur voulu")
    if close:
        reason += "\nSéries proches :\n" + "\n".join(f"- {c.libelle}" for c in close[:3])
    intent.raisons.append(reason)


def _named(question: str, pool: list[Candidate]) -> tuple[Words, Intent] | None:
    """La forme « libellé : pays, période » des propositions (D-061) : la série est désignée.

    Seul ce qui suit les deux-points est lu par les règles ; au moindre mot non lu à cet endroit,
    la question repasse par la lecture ordinaire.
    """
    label, separator, tail = question.rpartition(" : ")
    found = [c for c in pool if separator and plain(c.libelle) == plain(label)]
    if len(found) != 1:
        return None
    words, intent = Words(tail), Intent(designee=found[0].code)
    _read(words, intent)
    return None if intent.libres else (words, intent)


def _unknown_place(words: Words, pool: list[Candidate], stats_dir) -> bool:
    """Un mot à majuscule, lu par aucune règle et absent du vocabulaire : sans doute un lieu inconnu."""
    known = set().union(*(content(c.libelle) for c in pool))
    with (Path(stats_dir) / "synonymes.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            known |= content(row["terme"])
    return any(words.originals[i][0].isupper() and not words.lu[i] and words.words[i] not in OUTILS
               and norm(words.words[i]) not in known for i in range(1, len(words.words)))


def _outside_base(intent: Intent, pool: list[Candidate]) -> str | None:
    """Le motif quand aucune période demandée ne tombe dans les années de la base."""
    first = min((c.annees[0] for c in pool), default=0)
    last = max((c.annees[1] for c in pool), default=0)
    if intent.periodes:
        outside = not any(first <= year <= last for year, _ in intent.periodes)
    else:
        outside = bool(intent.depuis) and intent.depuis > last
    return f"aucune donnée pour cette période : les séries chargées vont de {first} à {last}" if outside else None


def link(question: str, stats_dir) -> Intent:
    pool = series(stats_dir)
    if named := _named(question, pool):
        words, intent = named
    else:
        words, intent = Words(question), Intent()
        _read(words, intent)
        intent.synonymes = synonyms(words.words, stats_dir)
    valid = [c for c in pool if not problems(intent, c)]
    # Série désignée : rien à classer (la recherche par mots n'a aucun mot).
    intent.candidats = valid if intent.designee else preferred(
        intent, ranked(valid, asked(intent), len(valid) or 1))[:MAX_CANDIDATES]
    if len(intent.candidats) > 1:
        intent.coude_a_coude = intent.candidats[1].score >= CLOSE * intent.candidats[0].score
    if NOT_CARRIED & set(words.words) or intent.comparaison or _unknown_place(words, pool, stats_dir):
        intent.sans_proposition = True
    currencies = re.sub(rf"\b({CURRENCIES}|guinee bissau|bissau guineen\w*)\b", " ", words.text)
    if re.search(rf"\b({NOT_LOADED})\b", words.text):
        intent.refus, intent.sans_proposition = "hors périmètre", True
        intent.raisons.append("le taux directeur fixé par la BCEAO n'est pas dans les tableaux chargés")
    elif outside := re.search(rf"\b({OUTSIDE})\b", currencies):
        intent.refus, intent.sans_proposition = "hors périmètre", True
        intent.raisons.append(f"« {outside[0]} » ne désigne ni un pays de l'UEMOA ni une devise couverte")
    elif reason := _outside_base(intent, pool):
        intent.refus, intent.sans_proposition = "donnée absente", True
        intent.raisons.append(reason)
    elif intent.ambigu or not intent.candidats:
        if not intent.candidats:
            _not_understood(words, intent, pool)
        if intent.ambigu:
            intent.refus, intent.sans_proposition = "question non comprise", True
            intent.raisons.append(intent.ambigu)
    return intent
