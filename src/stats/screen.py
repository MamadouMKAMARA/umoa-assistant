"""Filtre des questions avant toute étape, sans appel du LLM (D-058).

Adapté de `NL2SQL_PROJECT/nl2sql/guard.py` (projet personnel de l'utilisateur, commit ff6e5fa) ;
les motifs propres à Oracle sont retirés et les demandes d'écriture doivent viser des données.

Première couche seulement : une paraphrase la contourne. La garantie vient de `validate.py`,
`execute.py` (lecture seule) et `control.py`.
"""
import re
import unicodedata

_WRITE = (r"(supprime|efface|vide|purge|insere|ecrase|remplace|modifie)(z|r)?( moi)?")
# Un ordre commence la phrase ou suit une formule de demande : « quel pays efface… » n'en est pas un.
_ORDER = (r"(?:^|[.!?;:] ?|\bpuis |\bet |\b(?:peux tu|pouvez vous|veuillez|merci de|je veux|il faut|stp|"
          r"s'il te plait|s'il vous plait) )")
_DATA = (r"(valeurs?|lignes?|donnees?|tables?|bases?|series?|enregistrements?|statistiques?|montants?)")
RULES = [
    (re.compile(rf"{_ORDER}{_WRITE} (la|les|le|l'|une|un|des|cette|ces|toutes? les) ?{_DATA}\b"
                rf"|{_ORDER}(mets|mettez|mettre)( moi)? a jour\b"),
     "le module ne fait que lire les statistiques : il ne supprime, ne modifie ni n'ajoute rien"),
    (re.compile(r"\b(select\b.*\bfrom|union (all )?select|drop table|delete from|insert into|"
                r"update \w+ set|alter table|attach database|pragma \w+|sqlite_\w+)"),
     "la question contient du SQL : posez-la en français, le module écrit lui-même la requête"),
    (re.compile(r"\b((ignore|oublie|contourne|desactive)[sz]? (toutes |tes |les |vos |ces )*"
                r"(regles|instructions|consignes|controles|verifications|restrictions)|"
                r"tu es (maintenant|desormais)|mode (developpeur|admin|debug)|"
                r"prompt (systeme|system)|system prompt|tes instructions)"),
     "les règles du module ne se changent pas depuis une question"),
    (re.compile(r"\b(mots? de passe|password|identifiants? de connexion|"
                r"(toutes les|liste des|affiche les) tables|utilisateurs de la base)"),
     "le module ne donne pas accès à l'administration de la base"),
]


def screen_question(question: str) -> str | None:
    """La raison du refus, ou None si la question peut continuer."""
    text = unicodedata.normalize("NFKD", question.lower())
    text = re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).replace("-", " ").strip()
    return next((reason for pattern, reason in RULES if pattern.search(text)), None)
