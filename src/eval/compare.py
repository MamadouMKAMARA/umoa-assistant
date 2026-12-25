"""Comparaison de deux runs par bootstrap apparié (D-037).

Le bootstrap apparié tire, avec remise, des questions ; chaque tirage sert aux deux
runs, et on calcule l'écart moyen sur les questions tirées. Répété `n_boot` fois, cela
donne un intervalle de confiance à 95 % de l'écart.

Runs de recherche (colonne `recall@10`) : recall et rang réciproque, une hausse est un gain.
Runs de réponse (colonnes `a_refuser` et `refus`) : refus à tort, une BAISSE est un gain.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

ALPHA = 0.05  # seuil du test des signes (D-043)
CONCLUSION_PROVEN = "différence démontrée"
CONCLUSION_NOT_PROVEN = "pas de différence démontrée"


METRICS = ("recall@5", "recall@10", "reciprocal_rank")
LABELS = {
    "reciprocal_rank": "rang réciproque (MRR)",  # sa moyenne est le MRR
    "refus_a_tort": "refus à tort",
    "refus_ou_mixte": "refus ou réponse mixte",
}


def _read_rows(run_dir) -> dict[str, dict]:
    """Lit toutes les lignes de `per_question.csv` : {id: ligne}. Refuse un identifiant en double."""
    path = Path(run_dir) / "per_question.csv"
    if not path.exists():
        raise ValueError(f"{path} est absent (fichier non versionné) : régénérer le run")
    rows = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] in rows:
                raise ValueError(f"{path} : identifiant en double {row['id']}")
            rows[row["id"]] = row
    return rows


def _check_same_questions(rows_a: dict, rows_b: dict, column: str = "attendus") -> None:
    """Refuse deux runs aux identifiants ou à la colonne `column` différents (refus compris)."""
    if rows_a.keys() != rows_b.keys():
        only_a = sorted(rows_a.keys() - rows_b.keys())
        only_b = sorted(rows_b.keys() - rows_a.keys())
        raise ValueError(
            "Les deux runs n'ont pas les mêmes questions : "
            f"seulement dans A : {only_a} ; seulement dans B : {only_b}"
        )
    different = sorted(i for i in rows_a if rows_a[i][column] != rows_b[i][column])
    if different:
        raise ValueError(f"Les deux runs ont des `{column}` différents pour : {different}")


def _scores(rows: dict) -> dict[str, dict[str, float]]:
    """{id: {métrique: valeur}} pour les questions notées (recall vide = refus, écartée)."""
    scores = {}
    for qid, row in rows.items():
        if row["recall@10"] == "":
            continue
        rank = row["first_hit_rank"]
        scores[qid] = {
            "recall@5": float(row["recall@5"]),
            "recall@10": float(row["recall@10"]),
            "reciprocal_rank": 1 / int(rank) if rank else 0.0,
        }
    return scores


def _bootstrap_intervals(
    diffs: dict[str, list[float]], n_boot: int, rng: random.Random
) -> dict[str, tuple[float, float]]:
    """Intervalle à 95 % (percentiles 2,5 et 97,5) de l'écart moyen, pour chaque métrique.

    À chaque répétition, une seule liste d'indices de questions est tirée avec remise et
    appliquée à toutes les métriques : l'appariement vaut aussi entre métriques, et
    l'intervalle d'une métrique ne dépend pas des autres.
    """
    n = len(next(iter(diffs.values())))
    means = {name: [] for name in diffs}
    for _ in range(n_boot):
        picks = rng.choices(range(n), k=n)
        for name, values in diffs.items():
            means[name].append(sum(values[i] for i in picks) / n)
    # Rang de percentile « au plus près » : le p-ième percentile est la valeur de rang
    # ceil(p * n_boot) (1-based), donc d'indice ceil(p * n_boot) - 1. Calcul en entiers :
    # 0,025 et 0,975 ne sont pas exacts en flottant.
    low_rank = -(-25 * n_boot // 1000)
    high_rank = -(-975 * n_boot // 1000)
    result = {}
    for name, values in means.items():
        values.sort()
        result[name] = (values[max(low_rank - 1, 0)], values[high_rank - 1])
    return result


def sign_test_p_value(n_won: int, n_lost: int) -> float:
    """Test des signes exact bilatéral (D-043) ; les égalités sont déjà écartées.

    p = min(1, 2 x P(X <= min(gagnées, perdues))), X suivant Binomiale(gagnées + perdues, 1/2).
    Aucune question gagnée ni perdue : p = 1.
    """
    n = n_won + n_lost
    tail = sum(math.comb(n, k) for k in range(min(n_won, n_lost) + 1))
    return min(1.0, 2 * tail / 2**n)


def _is_answer_run(rows: dict) -> bool:
    """Un run de réponse a les colonnes `a_refuser` et `refus` ; un run de recherche, `recall@10`."""
    return any("a_refuser" in row and "refus" in row for row in rows.values())


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Intervalle de Wilson à 95 % d'une proportion `successes / n` (n > 0), borné à [0, 1]."""
    p = successes / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = z / denominator * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return max(0.0, center - half), min(1.0, center + half)


def _rate(count: int, n: int) -> dict:
    """Taux d'un run et son intervalle de Wilson."""
    low, high = wilson_interval(count, n)
    return {"count": count, "n": n, "rate": count / n, "ci_low": low, "ci_high": high}


def _summarize(
    ids: list[str], diffs: dict[str, list[float]], n_boot: int, seed: int,
    lower_is_better: bool = False,
) -> dict[str, dict]:  # fmt: skip
    """Écart B - A, intervalle, test des signes et conclusion, pour chaque métrique."""
    intervals = _bootstrap_intervals(diffs, n_boot, random.Random(seed))
    sign = -1 if lower_is_better else 1
    metrics = {}
    for name, values in diffs.items():
        low, high = intervals[name]
        won = [i for i, d in zip(ids, values) if sign * d > 0]
        lost = [i for i, d in zip(ids, values) if sign * d < 0]
        p_value = sign_test_p_value(len(won), len(lost))
        # D-043 : démontrée seulement si l'IC bootstrap exclut 0 ET le test des signes passe
        proven = (low > 0 or high < 0) and p_value < ALPHA
        metrics[name] = {
            "delta": sum(values) / len(ids),
            "ci_low": low,
            "ci_high": high,
            "conclusion": CONCLUSION_PROVEN if proven else CONCLUSION_NOT_PROVEN,
            "p_value": p_value,
            "won": won,
            "lost": lost,
        }
    return metrics


def _machine_warnings(run_a, run_b) -> list[str]:
    """Avertit si les deux runs ne viennent pas du même matériel (D-020), sans arrêter.

    Comparés dans `machine` (metrics.json) : la famille du système (`macOS`, `Linux`) et la
    carte graphique `gpu`, ou à défaut la puce `cpu_model` (vide sous certains Linux). La mémoire, le reste de `os` et les
    versions ne disent rien du type de matériel.
    """
    machines = {}
    for label, run in (("A", run_a), ("B", run_b)):
        path = Path(run) / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        machines[label] = metrics.get("machine") or {}
    missing = [label for label, machine in machines.items() if not machine]
    if missing:
        return [
            f"AVERTISSEMENT : empreinte de machine absente (run {' et '.join(missing)}) : "
            "impossible de vérifier que les deux runs viennent du même matériel (D-020)."
        ]
    systems = [m.get("os", "").split("-")[0] for m in machines.values()]
    chips = [m.get("gpu") or m.get("cpu_model") for m in machines.values()]
    if systems[0] != systems[1] or (all(chips) and chips[0] != chips[1]):
        a, b = (f"{chip or 'puce ?'} {system}".strip() for chip, system in zip(chips, systems))
        return [
            f"AVERTISSEMENT : matériel différent (A : {a} ; B : {b}) : "
            "deux runs ne se comparent que sur une même machine (D-020)."
        ]
    unknown = [label for label, chip in zip(machines, chips) if not chip]
    if unknown:
        return [
            f"AVERTISSEMENT : puce non renseignée (run {' et '.join(unknown)}) : "
            "matériel non vérifiable (D-020)."
        ]
    return []


def _compare_answers(rows_a: dict, rows_b: dict, n_boot: int, seed: int) -> dict:
    """Comparaison de deux runs de réponse sur le refus à tort."""
    _check_same_questions(rows_a, rows_b, "a_refuser")
    ids = sorted(i for i in rows_a if rows_a[i]["a_refuser"] == "non")
    if not ids:
        raise ValueError("aucune question à répondre dans les deux runs")
    columns = {"refus_a_tort": ["refus"]}  # métrique : colonnes dont un « oui » suffit
    if all("reponse_mixte" in rows[i] for rows in (rows_a, rows_b) for i in ids):
        columns["refus_ou_mixte"] = ["refus", "reponse_mixte"]
    flags = {
        name: [[any(rows[i][c] == "oui" for c in cols) for i in ids] for rows in (rows_a, rows_b)]
        for name, cols in columns.items()
    }
    diffs = {name: [fb - fa for fa, fb in zip(*both)] for name, both in flags.items()}
    metrics = _summarize(ids, diffs, n_boot, seed, lower_is_better=True)
    for name, (flags_a, flags_b) in flags.items():
        metrics[name]["rate_a"] = _rate(sum(flags_a), len(ids))
        metrics[name]["rate_b"] = _rate(sum(flags_b), len(ids))
    return {
        "kind": "reponse", "n_questions": len(ids), "seed": seed, "n_boot": n_boot,
        "metrics": metrics,
    }  # fmt: skip


def compare_runs(run_a, run_b, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Compare B à A (écart = B - A) pour chaque métrique par question.

    Deux runs de réponse : `refus_a_tort` (et `refus_ou_mixte` si les deux runs ont la
    colonne `reponse_mixte`) sur les questions à répondre, avec le taux de chaque run et
    son intervalle de Wilson, et les avertissements sur le matériel (`warnings`).

    Lève ValueError si n_boot <= 0, si un `per_question.csv` manque, a un identifiant en
    double, si l'on mélange un run de recherche et un run de réponse, si les deux runs n'ont
    pas les mêmes questions (identifiants et `attendus`, ou `a_refuser` pour la réponse), ou
    s'il n'y a aucune question notée (ou à répondre).
    """
    if n_boot <= 0:
        raise ValueError("n_boot doit être strictement positif")
    rows_a, rows_b = _read_rows(run_a), _read_rows(run_b)
    if _is_answer_run(rows_a) != _is_answer_run(rows_b):
        raise ValueError(
            "Un run de recherche (colonne recall@10) ne se compare pas à un run de réponse "
            "(colonnes a_refuser et refus)"
        )
    if _is_answer_run(rows_a):
        result = _compare_answers(rows_a, rows_b, n_boot, seed)
        return {**result, "warnings": _machine_warnings(run_a, run_b)}
    _check_same_questions(rows_a, rows_b)
    scores_a, scores_b = _scores(rows_a), _scores(rows_b)
    if scores_a.keys() != scores_b.keys():
        raise ValueError(
            "Questions de refus (recall vide) différentes : "
            f"{sorted(scores_a.keys() ^ scores_b.keys())}"
        )
    if not scores_a:
        raise ValueError("aucune question notée dans les deux runs")
    ids = sorted(scores_a)
    diffs = {m: [scores_b[i][m] - scores_a[i][m] for i in ids] for m in METRICS}
    metrics = _summarize(ids, diffs, n_boot, seed)
    return {"n_questions": len(ids), "seed": seed, "n_boot": n_boot, "metrics": metrics}


def format_report(result: dict) -> str:
    """Texte lisible de la comparaison (une ligne par métrique, puis gagnées et perdues)."""
    answers = result.get("kind") == "reponse"
    lines = [
        f"{result['n_questions']} questions {'à répondre' if answers else 'notées'} ; "
        f"graine {result['seed']} ; {result['n_boot']} tirages ; écart = B - A"
    ]
    if answers:
        lines[:0] = result["warnings"]
        lines.append(
            "Runs de réponse : une baisse est un gain ; "
            "gagnées = refusées en A, répondues en B ; perdues = l'inverse."
        )
        if "refus_ou_mixte" in result["metrics"]:
            lines.append(
                "Gagnées pour « refus ou réponse mixte » : refusées ou mixtes en A, ni l'un ni l'autre en B."
            )
    for name, m in result["metrics"].items():
        lines.append(
            f"{LABELS.get(name, name)}: écart {m['delta']:+.3f}, IC95 % [{m['ci_low']:+.3f} ; {m['ci_high']:+.3f}] "
            f"-> {m['conclusion']} (p = {m['p_value']:.3f} ; gagnées {len(m['won'])}, perdues {len(m['lost'])})"
        )
        for run in ("a", "b") if answers else ():
            r = m[f"rate_{run}"]
            lines.append(
                f"  {run.upper()} : {r['count']}/{r['n']} = {100 * r['rate']:.1f} %, "
                f"IC95 % Wilson [{100 * r['ci_low']:.1f} % ; {100 * r['ci_high']:.1f} %]"
            )
        lines.append(f"  gagnées : {', '.join(m['won']) or '-'} ; perdues : {', '.join(m['lost']) or '-'}")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Compare deux runs (bootstrap apparié, D-037).")
    parser.add_argument("run_a", help="dossier du run de référence (A)")
    parser.add_argument("run_b", help="dossier du run à juger (B)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args(argv)
    print(format_report(compare_runs(args.run_a, args.run_b, args.n_boot, args.seed)))


if __name__ == "__main__":
    main()
