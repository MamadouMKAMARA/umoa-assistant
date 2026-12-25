"""Vers quel module envoyer une question ? Des règles courtes, sans modèle (D-059).

Le signal « chiffres » ne dépend pas de la lecture stricte (`src.stats.link`) : une question
chiffrée mal comprise va quand même au module des chiffres, qui sait refuser et proposer.
Chaque règle qui décide écrit sa raison dans `raisons`.
"""
import csv
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from src.stats.download import STATS_DIR
from src.stats.link import (ALIASES, BETWEEN_PLACES, COMPARATIVE, CURRENCIES, LAST, MONTHS, MONTHS_WRITTEN, OUTSIDE,
                            REVERSING, UNION, WHICH)
from src.stats.match import GENERIC, LINKS, OUTILS, content, norm, plain, principal, series

PLACE = "|".join([*ALIASES.values(), OUTSIDE])
YEAR = r"(?:19|20)\d\d"
MONTH = "|".join(MONTHS)
# L'année d'un texte cité (« l'instruction de 2017 ») n'est pas une période demandée.
CITED_YEAR = (rf"\b(?:loi|instruction|directive|decision|circulaire|reglement)(?: uniforme)?(?: n)?(?: \d+){{0,3}}"
              rf"(?: (?:de|du))?(?: \d{{1,2}}(?:er)?)?(?: (?:{MONTH}))? {YEAR}")
IN_COUNTRY = {"Côte d'Ivoire": "en Côte d'Ivoire", "Guinée-Bissau": "en Guinée-Bissau", UNION: "dans l'UEMOA"}
# Obligation, interdiction, permission, plafond, délai, sanction, texte cité : ce qu'une règle fixe.
TEXTS = (r"doit|doivent|devra\w*|devoir|faut il|faut|peut (?:il|elle)|peuvent (?:ils|elles)|"
         r"peut on(?! (?:connaitre|savoir|avoir|obtenir|dire))|"  # « peut-on connaître le PIB » : pas une règle
         r"obligations?|oblige\w*|interdi\w+|permis|autorise\w*|delais?|sanction\w*|amendes?|peines?|puni\w*|"
         r"seuils?|plafonds?|montants? (?:maxim\w+|minim\w+)|articles?|instruction|loi|directive|decision|"
         r"circulaire|reglement\w*|textes?|en vigueur|abroge\w*|impos\w{1,3}(?<!impots)|exige\w*|prevoit|"
         r"soumis(?:e|es)?|assujetti\w*|concerne\w*|declare\w*|declarer|verifi\w+|identifi\w+|conserv\w+|"
         r"justificatif\w*|qu est ce qu un\w*")
# Mots généraux de la banque et de la réglementation : leur présence interdit de dire « hors sujet ».
DOMAIN = (r"banqu\w+|bancaire\w*|bceao|uemoa|umoa|cedeao|centif|lbc|blanchiment|terrorisme|financ\w+|"
          r"reglementation\w*|comptes?|clients?|clientele|etablissements?|institutions?|microfinance|assur\w+|"
          r"credits?|prets?|monnaie|argent|liquide|fonds|especes|paiements?|virements?|transferts?|depots?|"
          r"change|devises?|fcfa|cfa|agree\w*|agrements?|declar\w+|soupcons?|beneficiaires?|entreprises?|"
          r"societes?|identite|papiers?|documents?|registres?|controles?|surveillance|autorites?|economi\w+|"
          r"statistiques?")
# Tournure qui demande un chiffre : quantité, évolution, comparaison, classement.
FIGURE = (r"combien(?! de (?:temps|jours|mois|ans|annees))|a combien|"
          r"(?:quel|quelle|quels|quelles) (?:etait|etaient|a ete|ont ete)|quels? pays|classe\w*|"
          r"evolu\w+|progress\w+|augment\w+|diminu\w+|baisse\w*|cumul\w*|en moyenne|"
          r"(?:plus|moins) (?:eleve\w*|fort\w*|faible\w*|bas\w*|haut\w*|grand\w*|important\w*)|"
          r"(?:quel|quelle) (?:est|sont) (?:le|la|les|l) (?:taux|pib|masse|encours|dette|solde|cours)")
# Mots des libellés qui sont aussi les mots courants d'un texte (acteurs, actes, argent) ou des mots
# généraux (`GENERIC` de `src.stats`) : seuls, ils ne désignent aucune statistique.
WEAK = content(" ".join(GENERIC) + " banque institution client clientele etat operation paiement change vente achat "
               "devise transfert service compte point fonds depot credit pret actif principal utilisation remise ouverture "
               "ressource capital charge produit valeur total ensemble base secteur fonction autre personnel net "
               "annuel bceao memoire")


# Introduction avant deux-points (« Pour mon mémoire : »), retirée si elle ne porte aucune demande.
INTRO = re.compile(r"^([^:?!.;]{1,80}?)\s*:\s+(?=\S)")
# Mots de liaison et adverbes d'un libellé : ils ne désignent rien (listes de `src.stats`, plus « avec »).
STOP = {norm(word) for word in {*OUTILS, *LINKS, *REVERSING, *BETWEEN_PLACES, *COMPARATIVE.split("|"), "avec"}}
ASKING = (r"quel|quelle|quels|quelles|qui|que|qu|quand|comment|combien|pourquoi|est[- ]ce|"
          r"à partir|à qui|à quel|à quelle|dans quel|dans quelle|dites|donnez")
# Découpage d'une question double : « , et », « et » devant une interrogation, « puis », « ; »,
# fin d'une phrase.
CUT = re.compile(rf"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])|(?<=\?)\s+|\s*;\s*|\s*,\s*(?=et\b)|\s*,?\s+(?=puis\b)|"
                 rf"\s+(?=et\s+(?:{ASKING})\b)", re.IGNORECASE)
# Une partie qui renvoie à l'autre (« en ouvrir un », « les garder », « ce pays ») ne tient pas seule.
BACK = (r"en (?!matiere\b)\w+(?:er|ir|re)|(?<!il )y|"
        r"(?:faut il|faut|doit (?:t )?(?:il|elle|on)|peut (?:t )?(?:il|elle|on)|doit|peut|pour) (?:les|la|le|l) "
        r"\w+(?:er|ir|re)|"
        r"(?:ce|cet|cette|ces) (?!que\b|qu\b|qui\b)\w+|celui|celle|ceux|son|sa|ses|leurs?|"
        r"^(?:\w+ )?(?:doit|doivent|peut|peuvent) (?:t )?(?:il|elle|ils|elles)")


@dataclass(frozen=True)
class Route:
    modules: str  # « textes », « chiffres », « mixte » ou « aucun »
    parties: dict[str, str | None] = field(default_factory=dict)  # module -> question reçue ; None : non isolée
    raisons: list[str] = field(default_factory=list)
    blocage: str = ""  # ce que la partie chiffres répond quand elle ne reçoit rien


NOT_ISOLATED = "Je n'ai pas pu isoler la question chiffrée : posez-la seule"


def _vocabulary(stats_dir) -> tuple[set[str], set[str]]:
    """(mots des libellés, noms principaux des séries) : les seconds nomment à eux seuls un indicateur."""
    loaded = series(stats_dir)
    words = set().union(*(content(serie.libelle) for serie in loaded)) - STOP - WEAK
    # Le lot 2 ajoute des centaines de libellés : leurs noms principaux sont trop courants pour suffire.
    return words, {principal(serie.libelle) for serie in loaded if serie.lot == 1} & words


def _synonyms(stats_dir) -> list[str]:
    """Les façons familières de nommer une statistique (`synonymes.csv`)."""
    with (Path(stats_dir) / "synonymes.csv").open(encoding="utf-8", newline="") as handle:
        return [plain(row["terme"]) for row in csv.DictReader(handle)]


def _without_introduction(question: str, words: set[str], heads: set[str], synonyms: list[str]) -> str:
    """Une introduction qui ne nomme ni lieu, ni année, ni indicateur, ni règle est retirée."""
    found = INTRO.match(question)
    if not found:
        return question
    intro, rest = found[1], question[found.end():]
    signals = _Signals(intro, words, heads, synonyms)
    asks = re.match(rf"(?:{ASKING})\b", rest, re.IGNORECASE) or rest.rstrip().endswith("?")
    if not asks or signals.named or signals.rule or re.search(rf"\b(?:{PLACE}|{YEAR})\b", signals.text):
        return question
    return rest[0].upper() + rest[1:]


def _parts(question: str) -> list[str]:
    pieces = (re.sub(r"^(?:(?:et|puis)\s+)+", "", piece.strip(), flags=re.IGNORECASE) for piece in CUT.split(question))
    return [piece[0].upper() + piece[1:] for piece in pieces if plain(piece)]


@dataclass(frozen=True)
class _Context:
    """Les lieux, années et mois qu'un texte nomme."""

    places: tuple[str, ...]  # la façon de le redire : « au Mali »
    years: tuple[str, ...]
    months: tuple[str, ...]

    @classmethod
    def read(cls, question: str) -> "_Context":
        text = re.sub(rf"\b({CURRENCIES})\b", " ", plain(question))
        places = [IN_COUNTRY.get(name, f"au {name}") for name, pattern in ALIASES.items()
                  if name != UNION and re.search(rf"\b(?:{pattern})\b", text)]
        places += [f"pour « {match[0]} »" for match in re.finditer(rf"\b(?:{OUTSIDE})\b", text)]
        if not places and re.search(rf"\b(?:{ALIASES[UNION]})\b", text):  # l'Union, faute d'État nommé
            places = [IN_COUNTRY[UNION]]
        years = re.findall(rf"\b{YEAR}\b", re.sub(CITED_YEAR, " ", text))
        months = [MONTHS_WRITTEN[MONTHS.index(month)] for month in re.findall(rf"\b(?:{MONTH})\b", text)]
        return cls(*(tuple(dict.fromkeys(found)) for found in (places, years, months)))


def _with_context(part: str, question: _Context) -> tuple[str, list[str], list[str]]:
    """(partie complétée, ajouts, précisions à demander) : seul un lieu ou une date unique est repris."""
    own, text = _Context.read(part), plain(part)
    added, missing = [], []
    if not own.places and not re.search(rf"\b(?:{WHICH}|pays)\b", text):  # « quel pays » : aucun à reprendre
        if len(question.places) == 1:
            added.append(question.places[0])
        elif question.places:
            missing.append("le pays")
    if not re.search(rf"\b(?:{LAST})\b", text):
        month = not own.months and len(question.months) == 1 and len(question.years) <= 1
        year = not own.years and len(question.years) == 1
        if month:
            added.append(f"en {question.months[0]}" + (f" {question.years[0]}" if year else ""))
        elif year:
            added.append(f"en {question.years[0]}")
        if not own.years and len(question.years) > 1:
            missing.append("l'année")
        if not own.months and len(question.months) > 1 and not own.years:
            missing.append("le mois")
    if added:
        body = part.rstrip(" ?.!")
        part = f"{body} {' '.join(added)}{part[len(body):]}"
    return part, added, missing


class _Signals:
    """Ce qu'un morceau de question demande : une règle (textes), un chiffre, ou les deux."""

    def __init__(self, question: str, words: set[str], heads: set[str], synonyms: list[str],
                 whole: _Context | None = None):
        self.text = text = plain(question)
        terms = [term for term in synonyms if re.search(rf"\b{term}s?\b", text)]
        found = [word for word in text.split() if norm(word) in words]
        self.named = terms + found
        # Indicateur reconnu sans ambiguïté : un synonyme ou le nom principal d'une série.
        self.indicator = terms + [word for word in found if norm(word) in heads]
        # « déclarés à la centrale des risques » nomme une série : ce n'est pas une règle demandée.
        asked = text
        for term in terms:
            asked = re.sub(rf"\b{term}s?\b", " ", asked)
        self.rule = [match[0] for match in re.finditer(rf"\b(?:{TEXTS})\b", asked)]
        turn = bool(re.search(rf"\b(?:{FIGURE})\b", text))
        year = bool(re.search(rf"\b{YEAR}\b", text))
        country = bool(re.search(rf"\b(?:{PLACE})\b", text))
        # Morceau d'une question découpée : le pays ou l'année peuvent être dits ailleurs.
        elsewhere = bool(whole and (whole.places or whole.years))
        near = bool(whole and whole.places) or country
        self.figure = None  # la raison du signal « chiffres »
        if self.rule and not (year and country):
            pass  # dans une même proposition, la règle demandée l'emporte sur le montant
        elif self.named and (turn or year or country or elsewhere and not self.rule):
            self.figure = (f"chiffres : vocabulaire statistique ({', '.join(self.named)}) avec un pays, "
                           "une année ou une tournure de chiffre")
        elif not self.rule and (country and (turn or year) or turn and near):
            # Indicateur inconnu ou mal dit : la forme de la demande suffit, le module sait refuser.
            self.figure = "chiffres : un pays avec une année ou une tournure de chiffre"
        elif not self.rule and re.search(r"\bpays\b.*\b(?:plus|moins)\b", text):
            self.figure = "chiffres : classement de pays"
        self.kinds = {kind for kind, found in (("chiffres", self.figure), ("textes", self.rule)) if found}
        self.domain = bool(re.search(rf"\b(?:{DOMAIN})\b", text))

    def reason(self) -> str:
        return f"textes : obligation, sanction, seuil ou texte cité ({', '.join(self.rule)})"


def _rule_and_indicator(found: list[_Signals]) -> None:
    """Un indicateur reconnu et une règle : les deux modules, même sans pays ni année."""
    if not any(piece.rule for piece in found):
        return
    holders = [p for p in found if p.indicator and not p.rule] or [p for p in found if p.indicator]
    if any("chiffres" in p.kinds for p in found):
        holders = [p for p in holders if not p.rule]
    for piece in holders:
        piece.figure = f"chiffres : indicateur reconnu ({', '.join(piece.indicator)}) à côté d'une règle"
        piece.kinds.add("chiffres")


def route(question: str, stats_dir=STATS_DIR) -> Route:
    """Le ou les modules à appeler, la question que chacun reçoit et les raisons affichables."""
    try:
        words, heads = _vocabulary(stats_dir)
        synonyms = _synonyms(stats_dir)
        broken = False
    except (OSError, sqlite3.Error):  # base absente : les textes doivent quand même répondre
        words, heads, synonyms, broken = set(), set(), [], True
    question = _without_introduction(question, words, heads, synonyms)
    whole = _Signals(question, words, heads, synonyms)
    pieces = _parts(question)
    context = _Context.read(question)
    found = ([_Signals(piece, words, heads, synonyms, context) for piece in pieces]
             if len(pieces) > 1 else [whole])
    _rule_and_indicator(found)
    kinds = set().union(*(piece.kinds for piece in found))
    if "chiffres" in kinds:
        for piece in found:  # un morceau sans signal net est une demande à ne pas perdre : aux textes
            if not piece.kinds:
                piece.kinds.add("textes")
                kinds.add("textes")
    reasons = [piece.figure for piece in found if piece.figure]
    reasons += [piece.reason() for piece in found if piece.rule]
    if kinds == {"chiffres", "textes"}:
        return _mixed(question, pieces, found, reasons)
    if kinds:
        kind = kinds.pop()
        return Route(kind, {kind: question}, reasons)
    if whole.named or whole.domain:
        return Route("textes", {"textes": question},
                     ["textes : en cas de doute (vocabulaire du domaine sans demande de chiffre nette)"])
    if broken:  # sans vocabulaire, on ne peut pas dire « hors sujet » : le module dira la panne
        return Route("chiffres", {"chiffres": question},
                     ["chiffres : vocabulaire statistique illisible, hors sujet impossible à établir"])
    return Route("aucun", {}, ["aucun : hors périmètre, ni vocabulaire réglementaire ni statistique"])


def _mixed(question: str, pieces: list[str], found: list[_Signals], reasons: list[str]) -> Route:
    """Chaque module reçoit ses morceaux si la coupe est nette.

    Sinon les textes reçoivent la question entière, et les chiffres rien (`None`) : ils ne
    répondent jamais à une question qui porte aussi autre chose.
    """
    clean = len(pieces) > 1 and all(len(piece.kinds) == 1 for piece in found)
    if not clean:
        reasons.append("mixte : découpage pas net ; la question chiffrée n'est pas isolée")
        return Route("mixte", {"chiffres": None, "textes": question}, reasons, NOT_ISOLATED)
    parts = {}
    for kind in ("chiffres", "textes"):
        own = [i for i, signals in enumerate(found) if kind in signals.kinds]
        if any(i and re.search(rf"\b(?:{BACK})\b", found[i].text) for i in own):
            parts[kind] = question if kind == "textes" else None
            reasons.append(f"mixte : la partie {kind} renvoie à l'autre, " + (
                "elle reçoit la question entière" if kind == "textes" else "elle n'est pas isolée"))
        else:
            parts[kind] = _joined([pieces[i] for i in own])
    context, block = _Context.read(question), "" if parts["chiffres"] else NOT_ISOLATED
    # Les textes de l'UMOA valent pour tous les États : ni pays ni année à leur ajouter.
    if parts["chiffres"]:
        parts["chiffres"], added, missing = _with_context(parts["chiffres"], context)
        if added:
            reasons.append(f"chiffres : « {' '.join(added)} » repris de la question")
        if missing:
            parts["chiffres"], block = None, f"précisez {' et '.join(missing)}"
            reasons.append(f"chiffres : plusieurs valeurs possibles dans la question, {block}")
    return Route("mixte", parts, reasons, block)


def _joined(pieces: list[str]) -> str:
    text = pieces[0]
    for piece in pieces[1:]:
        text += (" " if text[-1] in ".?!" else " ; ") + piece
    return text
