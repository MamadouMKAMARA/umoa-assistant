"""Compte les renvois entre articles du corpus et teste s'ils ramènent les attendus manquants.

Lecture seule, sans modèle : `python scripts/count_cross_refs.py [--data RACINE]`,
où RACINE contient `indexes/` et `experiments/` (hors Git).
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

# Lancé par `python scripts/...`, le script n'a pas la racine du dépôt dans son chemin d'import.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest.cross_refs import OUTSIDE, extract_refs  # noqa: E402, F401 (OUTSIDE réexporté)

INDEX = "indexes/bge-m3-dispositions-nettoyage/chunks.jsonl"


def build_table(chunks):
    """Article -> ensemble des articles du corpus qu'il cite (lui-même exclu)."""
    existing = {(c["texte_id"], a) for c in chunks if c["citable"] for a in c["articles"]}
    table = {article: set() for article in existing}
    outside = set()
    for chunk in chunks:
        for article in chunk["articles"] if chunk["citable"] else []:
            source = (chunk["texte_id"], article)
            for ref in extract_refs(chunk["texte"], chunk["texte_id"]):
                if ref in existing and ref != source:
                    table[source].add(ref)
                elif ref not in existing:
                    outside.add(source)
    return table, outside


def _ranked_articles(trace, stage, k):
    """Articles distincts des `k` premiers passages, dans l'ordre."""
    candidates = next(s for s in trace["stages"] if s["name"] == stage)["candidates"][:k]
    return list(dict.fromkeys((c["texte_id"], a) for c in candidates for a in c["articles"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    data = parser.parse_args().data
    chunks = [json.loads(line) for line in (data / INDEX).open(encoding="utf-8")]
    table, outside = build_table(chunks)

    by_text = defaultdict(lambda: [0, 0, 0, 0])
    for (text, _), refs in table.items():
        row = by_text[text]
        row[0] += 1
        row[1] += bool(refs)
        row[2] += any(t == text for t, _ in refs)
        row[3] += any(t != text for t, _ in refs)
    print("texte | articles | citent un article du corpus | du même texte | d'un autre texte")
    for text, row in sorted(by_text.items()):
        print(text, *row, sep=" | ")
    print("total", *map(sum, zip(*by_text.values(), strict=True)), sep=" | ")
    print("liens distincts :", sum(map(len, table.values())), "; citent hors corpus :", len(outside))

    trace_file = data / "experiments/nettoyage/traces.jsonl"
    traces = {t["id"]: t for t in map(json.loads, trace_file.open(encoding="utf-8"))}
    print("\nquestion | k | manquants | ramenés par A→B | liés par B→A | articles ajoutés par A→B")
    for question in csv.DictReader(open("eval/questions.csv", encoding="utf-8")):
        expected = [e.strip().split(":") for e in question["attendus"].split(";") if e.strip()]
        for k in (5, 10):
            found = _ranked_articles(traces[question["id"]], "dense", k)
            missing = [(t, int(a)) for t, a in expected if (t, int(a)) not in found]
            added = set().union(*(table.get(a, set()) for a in found)) - set(found)
            forward = [(b, [a for a in found if b in table.get(a, ())]) for b in missing]
            backward = [(b, [a for a in found if a in table.get(b, ())]) for b in missing]
            print(question["id"], k, missing, [f for f in forward if f[1]],
                  [b for b in backward if b[1]], len(added), sep=" | ")


if __name__ == "__main__":
    main()
