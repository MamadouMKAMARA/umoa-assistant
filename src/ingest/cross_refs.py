"""Détection des renvois entre articles dans le texte d'une disposition."""
import re

UNIFORM_LAW = "LBC-01"
# Textes qui appliquent la Loi uniforme de 2023 ; LBC-05 (2017) vise la loi précédente.
APPLIES_UNIFORM_LAW = {"LBC-02", "LBC-03", "LBC-04", "LBC-06"}
OUTSIDE = "hors corpus"

_NUM = r"(?:premier|\d+(?!\d*(?:[°/]|\.\d)))"
_SUBDIVISION = r",?\s*(?:alinéas?|points?)\s+(?:premier|\d+(?:\s*[a-z]\))?|[a-z]\))(?:\s*(?:et|,)\s*[a-z]\))*"
_DETAIL = rf"(?:{_SUBDIVISION})?"
_LIST = rf"{_NUM}{_DETAIL}(?:\s*(?:,|et|ou|à)\s*{_NUM}{_DETAIL})*"
# « Article 5 : » en tête d'article est un titre, pas un renvoi : minuscule obligatoire.
_REF = re.compile(rf"\barticles?\s+({_LIST})(?=(.{{0,90}}))", re.S)
_OTHER_LAW = re.compile(
    r"^[\s,]*(?:ci-dessus\s*)?(?:du|de la|de l'|des)\s*"
    r"(?:Trait|Statuts|Convention|Code|Règlement|Acte|Directive|loi n|"
    r"Loi uniforme portant|Loi uniforme relative à la répression|Instruction n|Décision n)",
    re.I,
)
_LAW = re.compile(r"^[\s,]*(?:de|à) la (?:Loi uniforme|LU)\b", re.I)


def _numbers(expression):
    """« 16 à 18, 20 et 21 » -> [16, 17, 18, 20, 21] ; alinéas et points ignorés."""
    bare = re.sub(_SUBDIVISION, "", expression)
    tokens = re.findall(r"premier|\d+|à", bare)
    numbers = []
    for position, token in enumerate(tokens):
        if token == "à":
            continue
        value = 1 if token == "premier" else int(token)
        if position and tokens[position - 1] == "à" and numbers:
            numbers.extend(range(numbers[-1] + 1, value + 1))
        else:
            numbers.append(value)
    return numbers


def extract_refs(text, texte_id):
    """Articles cités par `text` : liste de (texte visé, numéro) ; texte visé `OUTSIDE` si autre loi."""
    refs = []
    for match in _REF.finditer(re.sub(r"\s+", " ", text).replace("’", "'")):
        after = match.group(2)
        if _OTHER_LAW.match(after):
            target = OUTSIDE
        elif _LAW.match(after) and texte_id != UNIFORM_LAW:
            target = UNIFORM_LAW if texte_id in APPLIES_UNIFORM_LAW else OUTSIDE
        else:
            target = texte_id
        refs.extend((target, number) for number in _numbers(match.group(1)))
    return refs
