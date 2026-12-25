"""Lecture du jeu de test `eval/questions.csv` (ticket 04)."""
import csv
import re
import unicodedata
from collections import Counter

from src.eval.metrics import Pair

# Valeurs admises (D-024, D-026, D-033, D-034). `niveau` est obligatoire depuis le ticket 06.
QUESTION_TYPES = ("simple", "synonyme", "multi-textes", "renvoi", "version", "piège", "refus")
LEVELS = ("1", "2", "3", "4")
ORIGINS = ("main", "llm-relu")
SETS = ("reglage", "test", "lot-textes")
REQUIRED_COLUMNS = (
    "id", "question", "texte_id", "article", "attendus", "type_question", "jeu", "niveau",
    "origine", "relecteur",
)
# Répartition visée des 60 questions du jeu de test (D-033).
TEST_SET_TARGETS = {
    "simple": 8, "synonyme": 10, "multi-textes": 10, "renvoi": 10, "version": 8, "piège": 6,
    "refus": 8,
}
# Au-dessus de ce ROUGE-L (sur les mots), deux questions sont des quasi-doublons (livre 2606.24937, p. 361).
NEAR_DUPLICATE_ROUGE_L = 0.7


def parse_expected(cell: str) -> set[Pair]:
    """Lit la colonne `attendus` : des couples `texte_id:article` séparés par « ; ».

    Les articles sont des entiers (une chaîne ne correspondrait jamais aux chunks).
    """
    if cell == "":
        return set()
    pairs = set()
    for item in cell.split(" ; "):
        text_id, sep, article = item.partition(":")
        if not text_id or not sep:
            raise ValueError(f"couple mal formé : {item!r}")
        pairs.add((text_id, int(article)))  # ValueError si l'article n'est pas un nombre
    return pairs


def _numbers_in_article_cell(cell: str) -> set[int]:
    """Numéros d'articles cités dans la colonne `article`, parenthèses supprimées.

    « Article 2 (définitions 2 et 51) » donne {2} ; « Articles 5 et 6 » donne {5, 6}.
    """
    without_parentheses = re.sub(r"\([^)]*\)", "", cell)
    return {int(n) for n in re.findall(r"\d+", without_parentheses)}


def check_consistency(rows: list[dict]) -> list[str]:
    """Compare `attendus` aux colonnes `texte_id` et `article` ; liste des problèmes.

    Règles d'appariement (le contenu entre parenthèses est toujours ignoré) :

    - un seul texte dans `texte_id` : chaque segment de `article` (séparés par « ; »)
      appartient à ce texte ;
    - autant de textes que de segments : on apparie par position
      (« Articles 5 et 6 » donne les articles 5 et 6 du texte correspondant) ;
    - sinon, les positions ne disent rien : on compare seulement l'ensemble des textes
      et l'ensemble des numéros.

    Dans les deux premiers cas, les couples déduits doivent être égaux à ceux de `attendus`.
    Liste vide si tout concorde.
    """
    problems = []
    for row in rows:
        expected = parse_expected(row["attendus"])
        texts = [t for t in row["texte_id"].split(" ; ") if t]
        segments = [s for s in row["article"].split(" ; ") if s]
        if len(texts) == 1 or len(texts) == len(segments):
            owners = texts * len(segments) if len(texts) == 1 else texts
            derived = {
                (text, number)
                for text, segment in zip(owners, segments)
                for number in _numbers_in_article_cell(segment)
            }
            if derived != expected:
                problems.append(
                    f"{row['id']} : attendus {sorted(expected)} différent de {sorted(derived)}"
                )
        else:
            if {t for t, _ in expected} != set(texts):
                problems.append(f"{row['id']} : textes de attendus différents de texte_id")
            numbers = _numbers_in_article_cell(row["article"])
            if {a for _, a in expected} != numbers:
                problems.append(f"{row['id']} : articles de attendus différents de article")
    return problems


def load_questions(path) -> list[dict]:
    """Lit le jeu de test : une liste de dictionnaires, un par question."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _words(text: str) -> list[str]:
    """Mots de la question en minuscules (NFC, casefold), sans ponctuation (base de la comparaison)."""
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


def rouge_l(first: list[str], second: list[str]) -> float:
    """ROUGE-L (mesure F) entre deux listes de mots, par plus longue sous-suite commune.

    F = 2 * LCS / (longueur 1 + longueur 2), sans dépendance extérieure.
    """
    if not first or not second:
        return 0.0
    previous = [0] * (len(second) + 1)
    for word in first:
        current = [0]
        for j, other in enumerate(second):
            current.append(previous[j] + 1 if word == other else max(previous[j + 1], current[j]))
        previous = current
    return 2 * previous[-1] / (len(first) + len(second))


def validate_questions(rows: list[dict], known_pairs: set[Pair]) -> list[str]:
    """Contrôle le jeu de questions ; liste des problèmes, vide si le jeu est valide.

    Chaque problème nomme la question et le champ fautif. `known_pairs` : les couples
    `(texte_id, article)` des dispositions du corpus.
    """
    header = rows[0].keys() if rows else ()
    absent = [name for name in REQUIRED_COLUMNS if rows and name not in header]
    if absent:  # sans ces colonnes, les autres contrôles lèveraient KeyError
        return [f"colonne {name} absente" for name in absent]
    problems = []
    well_formed = []  # lignes dont `attendus` se lit : les autres sont écartées des contrôles de couples
    for row in rows:
        try:
            parse_expected(row["attendus"])
        except ValueError as error:
            problems.append(
                f"{row['id']} : champ « attendus » : couple mal formé ({error}), "
                "format attendu « texte:article ; texte:article »"
            )
        else:
            well_formed.append(row)
    problems += check_consistency(well_formed)
    allowed = {
        "type_question": QUESTION_TYPES, "niveau": LEVELS, "origine": ORIGINS, "jeu": SETS,
    }
    for row in rows:
        for field, values in allowed.items():
            if field == "niveau" and row[field] == "":
                problems.append(f"{row['id']} : champ « niveau » : vide, valeur obligatoire (1 à 4)")
            elif row[field] not in values:
                problems.append(
                    f"{row['id']} : champ « {field} » : valeur {row[field]!r} hors liste {list(values)}"
                )
    for row in well_formed:
        expected = parse_expected(row["attendus"])
        if row["type_question"] == "refus" and expected:
            problems.append(f"{row['id']} : champ « attendus » : une question de refus n'en a aucun")
        elif row["type_question"] != "refus" and not expected:
            problems.append(f"{row['id']} : champ « attendus » : vide alors que la question n'est pas un refus")
        for pair in sorted(expected):
            if pair not in known_pairs:
                problems.append(
                    f"{row['id']} : champ « attendus » : {pair[0]}:{pair[1]} "
                    "absent des dispositions du corpus"
                )
    for i, later in enumerate(rows):
        for earlier in rows[:i]:
            words_earlier, words_later = _words(earlier["question"]), _words(later["question"])
            if words_earlier == words_later and earlier["jeu"] != later["jeu"]:
                problems.append(
                    f"{later['id']} : champ « jeu » : même question que {earlier['id']} "
                    f"(jeux {earlier['jeu']!r} et {later['jeu']!r}), les jeux doivent être disjoints"
                )
            elif words_earlier == words_later:
                problems.append(f"{later['id']} : champ « question » : doublon de {earlier['id']}")
            elif rouge_l(words_earlier, words_later) > NEAR_DUPLICATE_ROUGE_L:
                if earlier["jeu"] != later["jeu"]:
                    problems.append(
                        f"{later['id']} : champ « jeu » : fuite possible, quasi-doublon de "
                        f"{earlier['id']} d'un autre jeu ({earlier['jeu']!r} et {later['jeu']!r})"
                    )
                else:
                    problems.append(
                        f"{later['id']} : champ « question » : quasi-doublon de {earlier['id']} "
                        f"(ROUGE-L > {NEAR_DUPLICATE_ROUGE_L})"
                    )
    return problems


def type_gap_of_test_set(rows: list[dict]) -> dict[str, int]:
    """Écart par type entre les questions du jeu de test et la répartition de D-033.

    Négatif : il manque des questions de ce type ; positif : il y en a trop.
    """
    counts = Counter(row["type_question"] for row in rows if row["jeu"] == "test")
    return {kind: counts[kind] - target for kind, target in TEST_SET_TARGETS.items()}
