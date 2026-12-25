"""Vérification du SQL sur son arbre syntaxique (dialecte SQLite), avant exécution (D-058).

Adapté de `NL2SQL_PROJECT/nl2sql/verification/validator.py` (projet personnel de l'utilisateur,
commit ff6e5fa). Ne remplace pas la garde de `execute.py` : il refuse plus tôt et explique quoi
écrire, pour que le message puisse être renvoyé au modèle.
"""
from dataclasses import dataclass

import sqlglot
from sqlglot import exp


# Liste blanche : toute autre fonction est refusée. And, Or et If sont des « fonctions » pour sqlglot.
FUNCTIONS = (exp.Avg, exp.Max, exp.Min, exp.Sum, exp.Count, exp.Round, exp.Abs, exp.Case, exp.If,
             exp.And, exp.Or, exp.Exists)
COLUMNS = ("pays", "code", "indicateur", "annee", "mois", "valeur", "unite")


@dataclass(frozen=True)
class Violation:
    niveau: str  # parse | politique | catalogue | indicateur
    message: str


def validate(sql: str, *, allowed_codes) -> list[Violation]:
    """Violations du premier niveau qui échoue ; liste vide si la requête est acceptée."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except RecursionError:
        return [Violation("parse", "trop de parenthèses : simplifie la requête")]
    except sqlglot.errors.SqlglotError as error:
        return [Violation("parse", f"SQL illisible : écris une requête SELECT valide ({error})")]
    if len(statements) != 1:
        return [Violation("parse", "écris une seule instruction SELECT, sans rien après")]
    tree = statements[0]
    for level, check in (("politique", lambda: _policy(sql, tree)),
                         ("catalogue", lambda: _catalogue(tree)),
                         ("indicateur", lambda: _indicator(tree, allowed_codes))):
        messages = list(dict.fromkeys(check()))
        if messages:
            return [Violation(level, message) for message in messages]
    return []


def _policy(sql, tree):
    if not isinstance(tree, exp.Select):
        yield "écris une seule requête SELECT, sans UNION ni écriture"
        return
    if any(token.comments for token in sqlglot.tokenize(sql, read="sqlite")):
        yield "retire le commentaire"
    for node in tree.walk():
        if isinstance(node, (exp.Union, exp.Except, exp.Intersect)):
            yield "écris un seul SELECT, sans UNION : utilise IN (…) ou CASE WHEN"
        elif isinstance(node, exp.With) and node.args.get("recursive"):
            yield "retire RECURSIVE : aucune récursion"
        elif isinstance(node, exp.Join) and not _has_condition(node):
            yield "jointure sans condition : écris JOIN stats b ON a.pays = b.pays"
        elif isinstance(node, (exp.NEQ, exp.Not)) and _negates_other_than_country(node):
            yield "<> et NOT IN ne portent que sur pays : écris les valeurs voulues avec = ou IN (…)"
        elif isinstance(node, (exp.Like, exp.Glob)):
            yield "pas de LIKE : écris code = '…' avec un code proposé"
        elif isinstance(node, exp.Func) and not isinstance(node, FUNCTIONS):
            yield (f"fonction {node.sql(dialect='sqlite')[:40]} non autorisée : seules AVG, MAX, "
                   "MIN, SUM, COUNT, ROUND, ABS et CASE le sont")


def _negates_other_than_country(node):
    if isinstance(node.this, exp.Is) and isinstance(node.this.expression, exp.Null):
        return False  # IS NOT NULL
    return any(column.name.lower() != "pays" for column in node.find_all(exp.Column))


def _has_condition(join):
    """USING, ou un ON qui égale deux colonnes."""
    on = join.args.get("on")
    return bool(join.args.get("using")) or bool(on) and any(
        isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column)
        for eq in on.find_all(exp.EQ))


def _catalogue(tree):
    ctes = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    if "stats" in ctes:
        yield "donne un autre nom à la CTE : « stats » désigne la table"
    tables = list(tree.find_all(exp.Table))
    if not any(table.name.lower() == "stats" for table in tables):
        yield "lis la table : écris FROM stats"
    for table in tables:
        if table.db.lower() not in ("", "main") or table.name.lower() not in ctes | {"stats"}:
            yield f"table {table.sql(dialect='sqlite')[:40]} inconnue : écris FROM stats"
    names = set(COLUMNS) | {alias.alias.lower() for alias in tree.find_all(exp.Alias)} | {"*"}
    for column in tree.find_all(exp.Column):
        if column.name.lower() not in names:
            yield (f"colonne {column.name} inconnue (colonnes : {', '.join(COLUMNS)}) ; "
                   "un texte s'écrit entre apostrophes")


AGGREGATES = (exp.Avg, exp.Max, exp.Min, exp.Sum, exp.Count)


def _shape(tree):
    """La valeur rendue doit être celle de la base : ni calculée avec une constante, ni inventée."""
    for node in tree.find_all(exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod):
        if not (isinstance(node, exp.Sub) and (_aggregate(node.this) and _aggregate(node.expression)
                                               or _same_series(node))):
            yield (f"écris la valeur sans calcul : retire « {node.sql(dialect='sqlite')[:40]} » ; seul "
                   "l'écart de deux agrégats est admis : MAX(CASE WHEN …) - MAX(CASE WHEN …)")
    for select in tree.find_all(exp.Select):
        for column in select.expressions:
            yield from _output(column)


def _aggregate(node):
    while isinstance(node, (exp.Paren, exp.Round, exp.Abs)):
        node = node.this
    return isinstance(node, AGGREGATES)


def _same_series(node):
    """`a.valeur - b.valeur` en auto-jointure, les deux côtés filtrés sur le même code."""
    sides = (node.this, node.expression)
    select = node.find_ancestor(exp.Select)
    if not all(isinstance(side, exp.Column) and side.name.lower() == "valeur" for side in sides):
        return False
    aliases = _aliases(select)
    codes = []
    for side in sides:
        codes.append({value for condition in _conditions(select)
                      if _filters(condition, "code", side.table, len(aliases))
                      and isinstance(condition, exp.EQ)
                      for column in (condition.this, condition.expression)
                      if isinstance(column, exp.Column)
                      for value in _values(condition, column) or []})
    return all(side.table in aliases for side in sides) and len(codes[0]) == 1 and codes[0] == codes[1]


def _aliases(select):
    """Noms sous lesquels la table stats est lue directement par ce SELECT."""
    sources = [select.args.get("from_"), *select.args.get("joins", [])]
    return [source.this.alias_or_name for source in sources
            if source and isinstance(source.this, exp.Table) and source.this.name.lower() == "stats"]


def _conditions(select):
    """Conditions reliées par AND : elles s'appliquent toutes. Un LEFT JOIN … ON ne filtre pas."""
    wheres = [select.args.get("where"),
              *(join.args.get("on") for join in select.args.get("joins", []) if not join.side)]
    return [condition.unnest() for where in wheres if where
            for condition in (where.this if isinstance(where, exp.Where) else where).unnest().flatten()]


def _output(node):
    """Parcourt une colonne rendue jusqu'aux colonnes de la base."""
    if isinstance(node, (exp.Column, exp.Star, exp.Sub)):
        return  # les soustractions sont contrôlées par `_shape`
    if isinstance(node, exp.Case):
        # Une constante est admise dans une branche de CASE, pas une valeur modifiée.
        branches = [branch.args["true"] for branch in node.args["ifs"]] + [node.args.get("default")]
        for branch in branches:
            if branch is not None and not isinstance(branch, (exp.Literal, exp.Null)):
                yield from _output(branch)
    elif isinstance(node, exp.Literal):
        yield f"retire la constante {node.sql(dialect='sqlite')[:40]} : rends des colonnes de stats"
    elif isinstance(node, exp.Count) and isinstance(node.this, exp.Distinct):
        for child in node.this.expressions:
            yield from _output(child)
    elif isinstance(node, (exp.Alias, exp.Paren, exp.Round, *AGGREGATES)):
        # Le second argument de ROUND (le nombre de décimales) n'est pas une valeur rendue.
        for child in [node.this, *node.expressions]:
            yield from _output(child)
    elif isinstance(node, exp.Abs):
        yield from _output(node.this)
    else:
        yield (f"« {node.sql(dialect='sqlite')[:40]} » modifie la valeur : rends la colonne, un "
               "agrégat, ROUND ou ABS")


def _indicator(tree, allowed_codes):
    yield from _shape(tree)
    codes = ", ".join(sorted(allowed_codes))
    write_code = f"écris code = '…' ou code IN (…) avec : {codes}"
    for column in tree.find_all(exp.Column):
        name = column.name.lower()
        if name in ("annee", "mois") and isinstance(column.parent, exp.Predicate):
            for other in column.parent.iter_expressions():
                if isinstance(other, exp.Literal) and other.is_string:
                    yield f"écris {name} = {other.this}, sans apostrophes : {name} est un nombre"
        if name == "code" and isinstance(column.parent, exp.Predicate):
            if not _compares_to(column.parent, column, allowed_codes):
                yield f"comparaison de code refusée : {write_code}"
    for table in tree.find_all(exp.Table):
        direct = isinstance(table.parent, (exp.From, exp.Join)) and isinstance(table.parent.parent, exp.Select)
        if table.name.lower() == "stats" and not direct:
            yield "écris FROM stats, sans parenthèses autour de la table"
    for select in tree.find_all(exp.Select):
        aliases = _aliases(select)
        if not aliases:
            continue
        conditions = _conditions(select)
        for alias in aliases:
            if not any(_filters(c, "code", alias, len(aliases)) for c in conditions):
                yield f"filtre sur le code absent pour {alias} : {write_code}"
        if not any(_filters(c, "annee", alias, 1) for c in conditions for alias in aliases):
            yield "filtre sur l'année absent : écris annee = 2024, annee IN (…) ou BETWEEN … AND …"


def _values(predicate, column):
    """Les valeurs littérales auxquelles `column` est comparée ; None si ce n'en sont pas."""
    if isinstance(predicate, exp.In):
        others = predicate.expressions if predicate.this is column else []
    elif isinstance(predicate, exp.Between):
        others = [predicate.args["low"], predicate.args["high"]] if predicate.this is column else []
    else:
        others = [predicate.expression if predicate.this is column else predicate.this]
    literal = others and all(isinstance(value, exp.Literal) for value in others)
    return [value.this for value in others] if literal else None


def _compares_to(predicate, column, allowed_codes):
    if not isinstance(predicate, (exp.EQ, exp.In)):
        return False
    other = predicate.expression if predicate.this is column else predicate.this
    if isinstance(other, exp.Column) and other.name.lower() == "code":
        return True
    values = _values(predicate, column)
    return values is not None and set(values) <= set(allowed_codes)


def _filters(condition, name, alias, tables):
    """Vrai si la condition restreint la colonne `name` de la table `alias` à des valeurs écrites."""
    if isinstance(condition, exp.Or):  # (annee=2021 OR annee=2023) : chaque branche doit filtrer
        return all(_filters(part.unnest(), name, alias, tables) for part in condition.flatten())
    if not isinstance(condition, (exp.EQ, exp.In, exp.Between, exp.GT, exp.GTE, exp.LT, exp.LTE)):
        return False
    return any(column.name.lower() == name and (column.table == alias or tables == 1)
               and _values(condition, column) is not None
               for column in (condition.this, condition.expression) if isinstance(column, exp.Column))
