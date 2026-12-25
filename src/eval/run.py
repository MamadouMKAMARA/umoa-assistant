"""Lancement d'un run d'évaluation (ticket 04, D-010, D-014).

La recherche est injectée : `search(question, k) -> list[dict]`. Chaque chunk renvoyé porte
au moins `chunk_id`, `score`, `texte_id`, `articles` (liste d'entiers), `parties`, `start`, `end`.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import statistics
import subprocess
import time
import warnings
from pathlib import Path

import pymupdf
import yaml

from src.eval.metrics import mrr, recall_at_k
from src.eval.questions import (
    SETS,
    TEST_SET_TARGETS,
    Pair,
    load_questions,
    parse_expected,
    type_gap_of_test_set,
    validate_questions,
)
from src.ingest.cleaning import clean_pages, rules_sha
from src.ingest.structure import locate_parts
from src.registry import load_registry_or_exit
from src.retrieval.bm25 import BM25Index, tokenization_config
from src.retrieval.cache import CachedReranker, DiskCache, PrecomputedEmbeddings, unload_ollama
from src.retrieval.fusion import RRF_K
from src.retrieval.index import CHUNKING, check_fresh, embedding_digest, ollama_embed
from src.retrieval.index import load as load_index
from src.retrieval.pipeline import DEPTH, RERANK_DEPTH, Pipeline
from src.retrieval.vocabulary import load_vocabulary
from src.trace import git_state, machine_fingerprint, trace_stage, trace_versions

ROOT = Path(__file__).resolve().parent.parent.parent


def chunk_pairs(chunk: dict) -> set[Pair]:
    """Ensemble des couples (texte_id, article) recouverts par un chunk."""
    for article in chunk["articles"]:
        if type(article) is not int:  # bool est un int en Python : refusé aussi
            raise TypeError(f"article non entier dans le chunk {chunk['chunk_id']} : {article!r}")
    return {(chunk["texte_id"], article) for article in chunk["articles"]}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _aggregate(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "recall@5": _mean([r["recall@5"] for r in rows]),
        "recall@10": _mean([r["recall@10"] for r in rows]),
        "mrr": _mean([r["rr"] for r in rows]),
    }


def _aggregate_by(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return {name: _aggregate(group) for name, group in groups.items()}


EMPTY_CLASS = "(vide)"  # classe des questions dont `niveau` ou `origine` est absent ou vide


THIN_HIT_CHARS = 100  # en dessous, un article « trouvé » ne l'est que par son bord (D-014)


def _thin_hits(expected: set[Pair], chunks: list[dict], article_spans: dict) -> int:
    """Articles attendus trouvés dont le meilleur chunk partage moins de THIN_HIT_CHARS."""
    count = 0
    for pair in expected:
        covering = [c for c in chunks if pair in chunk_pairs(c)]
        if not covering:
            continue  # non trouvé : ce n'est pas une indulgence
        best = max(shared_chars(c, pair[0], article_spans[pair]) for c in covering)
        if best < THIN_HIT_CHARS:
            count += 1
    return count


def _pairs_text(pairs) -> str:
    """Couples triés au format de la colonne `attendus` : « LBC-01:2 ; LBC-03:5 »."""
    return " ; ".join(f"{text_id}:{article}" for text_id, article in sorted(pairs))


def _as_pipeline(search, stage_name: str, k: int):
    """Un pipeline tel quel ; une simple fonction `search(question, k)` devient un pipeline
    à une étape nommée `stage_name` (le type de recherche : `dense`, `fake`).
    """
    if hasattr(search, "run"):
        return search
    return Pipeline({stage_name: search}, k)


def duration_summary(durations_ms: list[float]) -> dict:
    """Médiane et P95 (au rang le plus proche : valeur de rang ⌈0,95 n⌉, sans interpolation)."""
    ordered = sorted(durations_ms)
    return {
        "median": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def latency_by_stage(stage_lists: list[list[dict]]) -> dict:
    """p50 et p95 de la durée de chaque étape, sur toutes les questions (ticket 05, D-029).

    `stage_lists` : une liste d'étapes (`{name, duration_ms, ...}`) par question. Une étape
    qu'aucune question n'a passée n'apparaît pas. p50 est la médiane ; p95 est au rang le plus
    proche (`duration_summary`) ; `n` est le nombre de mesures.
    """
    durations: dict[str, list[float]] = {}
    for stages in stage_lists:
        for stage in stages:
            durations.setdefault(stage["name"], []).append(stage["duration_ms"])
    result = {}
    for name, values in durations.items():
        summary = duration_summary(values)
        result[name] = {"p50": summary["median"], "p95": summary["p95"], "n": len(values)}
    return result


def first_losing_stage(
    expected: set[Pair], found_by_stage: dict[str, set[Pair]], reservoir: set[Pair] | None = None
) -> str:
    """Nom de la première étape qui perd un couple attendu dans son top 10 (« » si aucune).

    Sans étape `fused` (une recherche seule, ou des étapes en série), c'est la première
    étape, dans l'ordre, dont le top 10 ne contient pas tous les couples attendus. Avec une
    fusion, les recherches tournent en parallèle : « » si le top 10 fusionné contient tous
    les couples attendus ; sinon, pour chaque couple manquant, `retrievers` si aucune
    recherche ne l'a dans son top 10, `fused` sinon ; `fused` dès qu'un couple manquant est
    de ce second type, `retrievers` sinon.

    Avec une étape `rerank` (recherche dense puis reclassement de ses N candidats) : « » si
    le top 10 du reranker contient tous les couples attendus ; sinon `rerank` si un couple
    manquant était dans le réservoir (`reservoir` : couples des N candidats denses, pas
    seulement de leur top 10), `dense` sinon.
    """
    if "rerank" in found_by_stage:
        if found_by_stage["rerank"] == expected:
            return ""
        held = reservoir if reservoir is not None else found_by_stage["dense"]
        return "rerank" if any(pair in held for pair in expected - found_by_stage["rerank"]) else "dense"
    if "fused" not in found_by_stage:
        for name, found in found_by_stage.items():
            if found != expected:
                return name
        return ""
    fused = found_by_stage["fused"]
    if fused == expected:
        return ""
    union = set().union(*(f for name, f in found_by_stage.items() if name != "fused"))
    # Un couple absent du top 10 fusionné mais tenu par une recherche : perdu par la fusion.
    return "fused" if any(pair in union for pair in expected - fused) else "retrievers"


def evaluate(
    questions: list[dict], search, article_spans: dict, k: int = 10, clock=time.perf_counter,
    stage_name: str = "dense", embedding_info: dict | None = None,
) -> dict:  # fmt: skip
    """Interroge `search` pour chaque question et calcule métriques, lignes et traces.

    Les questions de refus (aucun couple attendu) sont exclues des moyennes, mais figurent
    dans `rows` (scores vides) et `traces`. `article_spans` doit contenir l'intervalle de
    chaque article attendu. `indulgences` compte, sur les questions notées, les articles
    trouvés sur un simple bord et les places du top k prises hors dispositif.

    `clock` (injectable) mesure la durée de chaque recherche, en secondes. `search` est un
    pipeline (méthode `run`) ou une simple fonction, enveloppée dans une étape `stage_name`.

    `embedding_info` (facultatif, ticket 08b) : question -> `{source, duration_ms}` de
    l'embedding calculé en phase 1 ; il s'ajoute à la trace de la première étape
    (`embedding`) et sa durée s'ajoute à celle de la question (`search_ms`).

    Renvoie {"metrics": ..., "rows": [...], "traces": [...]}.
    """
    scored = []
    rows = []
    traces = []
    thin_hits = 0
    non_dispositif_slots = 0
    stage_rows: dict[str, list[dict]] = {}
    durations_ms = []
    all_stages = []
    pipeline = _as_pipeline(search, stage_name, k)
    for q in questions:
        expected = parse_expected(q["attendus"])
        start = clock()
        result = pipeline.run(q["question"], k)
        chunks, stages = result["candidates"], result["stages"]
        embedding = (embedding_info or {}).get(q["question"])
        duration_ms = (clock() - start) * 1000
        if not hasattr(search, "run"):  # une seule étape : sa durée est celle de la question,
            stages[0]["duration_ms"] = duration_ms  # lue sur l'horloge injectée (run rejouable)
        timed = [dict(s) for s in stages]
        if embedding:  # embedding calculé en phase 1 (08b) : compté dans la première étape
            timed[0]["duration_ms"] += embedding["duration_ms"]
        all_stages.append(timed)
        durations_ms.append(duration_ms + (embedding["duration_ms"] if embedding else 0))
        ranked = [chunk_pairs(c) for c in chunks]
        traces.append(
            {
                "id": q["id"],
                "chunks": [
                    {
                        "chunk_id": c["chunk_id"],
                        "score": c["score"],
                        "texte_id": c["texte_id"],
                        "articles": c["articles"],
                        "parties": c["parties"],
                        "shared_chars": {
                            _pairs_text([p]): shared_chars(c, p[0], article_spans[p])
                            for p in sorted(expected)
                        },
                    }
                    for c in chunks
                ],
                "stages": [trace_stage(stage) for stage in stages],
            }
        )
        if embedding:
            traces[-1]["stages"][0]["embedding"] = embedding
        row = {
            "id": q["id"],
            "type_question": q["type_question"],
            "difficulte": q["difficulte"],
            "attendus": _pairs_text(expected),
            "trouves@10": "",
            "recall@5": "",
            "recall@10": "",
            "first_hit_rank": "",
            "first_losing_stage": "",
        }
        rows.append(row)
        if not expected:
            continue
        found = {p for c in ranked[:10] for p in c if p in expected}
        row["trouves@10"] = _pairs_text(found)
        row["recall@5"] = recall_at_k(expected, ranked, 5)
        row["recall@10"] = recall_at_k(expected, ranked, 10)
        rr = mrr(expected, ranked, k)
        row["first_hit_rank"] = round(1 / rr) if rr else ""
        thin_hits += _thin_hits(expected, chunks, article_spans)
        non_dispositif_slots += sum(1 for c in chunks if "dispositif" not in c["parties"])
        found_by_stage = {}
        for stage in stages:
            stage_ranked = [chunk_pairs(c) for c in stage["candidates"]]
            stage_rr = mrr(expected, stage_ranked, k)
            stage_found = {p for c in stage_ranked[:10] for p in c if p in expected}
            found_by_stage[stage["name"]] = stage_found
            stage_rows.setdefault(stage["name"], []).append(
                {
                    "recall@5": recall_at_k(expected, stage_ranked, 5),
                    "recall@10": recall_at_k(expected, stage_ranked, 10),
                    "rr": stage_rr,
                }
            )
        reservoir = {
            p for c in stages[0]["candidates"] for p in chunk_pairs(c) if p in expected
        }  # tous les candidats de la première étape (N pour dense + reranker)
        row["first_losing_stage"] = first_losing_stage(expected, found_by_stage, reservoir)
        scored.append(
            {
                "type_question": q["type_question"],
                "difficulte": q["difficulte"],
                "niveau": q.get("niveau") or EMPTY_CLASS,
                "origine": q.get("origine") or EMPTY_CLASS,
                "recall@5": row["recall@5"],
                "recall@10": row["recall@10"],
                "rr": rr,
            }
        )
    metrics = {
        "n_questions": len(questions),
        "n_scored": len(scored),
        "global": _aggregate(scored),
        "by_type": _aggregate_by(scored, "type_question"),
        "by_difficulty": _aggregate_by(scored, "difficulte"),
        "by_niveau": _aggregate_by(scored, "niveau"),
        "by_origine": _aggregate_by(scored, "origine"),
        "search_ms": duration_summary(durations_ms),
        "latency_ms": latency_by_stage(all_stages),
        "by_stage": {name: _aggregate(group) for name, group in stage_rows.items()},
        "indulgences": {
            "thin_hits": thin_hits,
            "thin_hit_chars": THIN_HIT_CHARS,
            "non_dispositif_slots": non_dispositif_slots,
        },
    }
    return {"metrics": metrics, "rows": rows, "traces": traces}


def shared_chars(chunk: dict, text_id: str, article_span: tuple[int, int]) -> int:
    """Nombre de caractères communs au chunk et à l'intervalle [début, fin[ d'un article.

    Zéro si le chunk n'appartient pas au texte `text_id` (les positions de deux textes
    ne se comparent pas).
    """
    if chunk["texte_id"] != text_id:
        return 0
    start, end = article_span
    return max(0, min(chunk["end"], end) - max(chunk["start"], start))


ROW_COLUMNS = [
    "id", "type_question", "difficulte", "attendus",
    "trouves@10", "recall@5", "recall@10", "first_hit_rank", "first_losing_stage",
]  # fmt: skip


CONFIG_KEYS = (
    "questions_sha", "inventory_sha", "corpus", "corpus_sha", "extraction", "chunking",
    "retrieval", "pipeline", "bm25", "reranker", "generation", "jeu", "citable_only",
    "vocabulary",
)  # fmt: skip


def config_sha(config: dict) -> str:
    """Empreinte de ce qui décrit la configuration (`CONFIG_KEYS`).

    On exclut `run_id`, `date`, `hypothesis`, `git_commit` et `git_dirty` : ils changent à
    chaque run sans changer la configuration. Sérialisation stable (clés triées).
    """
    described = {key: config[key] for key in CONFIG_KEYS if key in config}
    text = json.dumps(described, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_run(
    run_dir, config: dict, questions: list[dict], search, article_spans: dict,
    clock=time.perf_counter, versions: dict | None = None, embedding_info: dict | None = None,
    machine: dict | None = None,
) -> None:  # fmt: skip
    """Écrit le dossier d'un run : config.yaml, metrics.json, per_question.csv, traces.jsonl.

    Lève FileExistsError si le dossier existe déjà : un run ne se modifie pas (D-010).
    `versions` (facultatif) apporte les empreintes que la config ne contient pas :
    `index_sha` et `inventory_sha`. Chaque trace est en version 2 (`schema_version`).
    `machine` (facultatif) : l'empreinte de la machine, ajoutée à metrics.json (ticket 05).
    """
    run_dir = Path(run_dir)
    k = config.get("retrieval", {}).get("k", 10)
    stage_name = config.get("retrieval", {}).get("type", "dense")
    result = evaluate(
        questions, search, article_spans, k, clock, stage_name, embedding_info
    )  # avant écriture  # fmt: skip
    if machine is not None:  # absent des runs anciens et des tests : leurs métriques restent identiques
        result["metrics"]["machine"] = machine
    run_dir.mkdir(parents=True)  # FileExistsError si le dossier existe
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(result["metrics"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with open(run_dir / "per_question.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["rows"])
    versions = versions or {}
    run_versions = trace_versions(
        git_commit=config.get("git_commit"),
        git_dirty=config.get("git_dirty"),
        index_sha=versions.get("index_sha"),
        inventory_sha=versions.get("inventory_sha"),
        embedding_model=config.get("retrieval", {}).get("embedding_model"),
        embedding_digest=config.get("retrieval", {}).get("embedding_digest"),
        prompt_sha=None,  # pas de génération dans la recherche seule
        config_sha=config_sha(config),
    )
    if versions.get("skipped"):  # textes non indexés ; absent des runs de la baseline
        run_versions["skipped"] = versions["skipped"]
    with open(run_dir / "traces.jsonl", "w", encoding="utf-8") as f:
        for trace in result["traces"]:
            line = {"schema_version": 2, "versions": run_versions, **trace}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def sha256_file(path) -> str:
    """Empreinte SHA-256 (hexadécimale) du contenu d'un fichier."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corpus_hashes(corpus_dir, text_ids: list[str]) -> dict[str, str]:
    """Empreinte de `<corpus_dir>/<id>/pages.jsonl` pour chaque texte qui en a un."""
    return {
        text_id: sha256_file(Path(corpus_dir) / text_id / "pages.jsonl")
        for text_id in text_ids
        if (Path(corpus_dir) / text_id / "pages.jsonl").exists()
    }


def tesseract_version() -> str:
    """Version de Tesseract, par exemple « tesseract 5.5.0 » (première ligne de --version)."""
    out = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, check=True)
    # Selon les versions, la ligne de version est sur stdout ou sur stderr.
    first_line = (out.stdout or out.stderr).splitlines()[0]
    return first_line.strip()


K = 10  # nombre de candidats gardés par la recherche : le seul k, écrit dans `retrieval.k`
FAKE_HYPOTHESIS = "run factice : teste la chaîne, pas la recherche"


def inventory_ids(inventory_path) -> list[str]:
    """Identifiants des textes de l'inventaire, dans l'ordre du fichier."""
    with open(inventory_path, encoding="utf-8", newline="") as f:
        return [row["id"] for row in csv.DictReader(f)]


def build_config(
    run_id: str, questions_path, corpus_dir, text_ids: list[str],
    git: tuple[str, bool], tesseract: str, k: int = 10, *,
    date: str, hypothesis: str, chunking: dict, pymupdf_version: str, inventory_sha: str,
    embedding_model: str | None = None, embedding_digest: str | None = None,
    reranker: dict | None = None,
) -> dict:  # fmt: skip
    """Contenu de config.yaml : de quoi relancer le run et reconnaître ce qui a changé.

    `git`, `tesseract` et `pymupdf_version` sont passés en paramètres : ils viennent de
    `git_state`, `tesseract_version` et pymupdf, mais restent remplaçables dans les tests.
    `chunking` est le dictionnaire des paramètres réellement utilisés. Sans
    `embedding_model`, la recherche est factice (`type: fake`) ; sinon elle est dense.
    `reranker` (facultatif) : `describe()` du reranker (modèle, révision, troncature, matériel,
    lots) ; sans lui, la clé `reranker` vaut `none`.
    """
    return {
        "run_id": run_id,
        "date": date,
        "hypothesis": hypothesis,
        "git_commit": git[0],
        "git_dirty": git[1],
        "questions": str(questions_path),
        "questions_sha": sha256_file(questions_path),
        "corpus": text_ids,
        "corpus_sha": corpus_hashes(corpus_dir, text_ids),
        "inventory_sha": inventory_sha,  # empreinte du registre des textes (D-016)
        "extraction": {
            "tool": "pymupdf", "pymupdf": pymupdf_version, "ocr": tesseract, "min_chars": 50,
        },
        "chunking": chunking,
        "retrieval": {
            "type": "fake" if embedding_model is None else "dense",
            "embedding_model": embedding_model,
            "embedding_digest": embedding_digest,
            "k": k,
        },
        "reranker": reranker or "none",
        "generation": "none",
    }


def diff_config(old: dict, new: dict) -> list[str]:
    """Clés qui diffèrent entre deux configs : questions, textes, chunking, pipeline, k, modèle, digest.

    Liste vide si les empreintes sont identiques (la date, l'hypothèse ou le commit
    ne comptent pas). Une clé par texte : « corpus_sha.LBC-02 ».
    """
    changed = []
    if old.get("questions_sha") != new.get("questions_sha"):
        changed.append("questions_sha")
    old_corpus, new_corpus = old.get("corpus_sha", {}), new.get("corpus_sha", {})
    for text_id in sorted(set(old_corpus) | set(new_corpus)):
        if old_corpus.get(text_id) != new_corpus.get(text_id):
            changed.append(f"corpus_sha.{text_id}")
    if old.get("inventory_sha") != new.get("inventory_sha"):
        changed.append("inventory_sha")
    if old.get("jeu") != new.get("jeu"):  # jeu choisi par --jeu ; absent sans l'option
        changed.append("jeu")
    if old.get("citable_only") != new.get("citable_only"):  # absent sans --citable-only
        changed.append("citable_only")
    if old.get("vocabulary") != new.get("vocabulary"):  # absent sans --vocabulary
        changed.append("vocabulary")
    if old.get("chunking") != new.get("chunking"):
        changed.append("chunking")
    if old.get("pipeline") != new.get("pipeline"):
        changed.append("pipeline")
    if old.get("bm25") != new.get("bm25"):  # k1, b et tokenisation ; absent sans BM25
        changed.append("bm25")
    if old.get("reranker") != new.get("reranker"):  # modèle, révision, matériel, versions
        changed.append("reranker")
    old_retrieval, new_retrieval = old.get("retrieval", {}), new.get("retrieval", {})
    for key in ("k", "embedding_model", "embedding_digest"):
        if old_retrieval.get(key) != new_retrieval.get(key):
            changed.append(f"retrieval.{key}")
    return changed


def load_article_spans(corpus_dir, text_ids: list[str], cleaning=()) -> dict:
    """Intervalles {(texte_id, article): (début, fin)} obtenus par `locate_parts`.

    `cleaning` : règles de nettoyage appliquées aux pages d'abord, comme à la construction de
    l'index : chunks et intervalles doivent porter sur le même texte (sinon les décalages
    de `shared_chars` sont faux sans bruit).
    """
    spans = {}
    for text_id in text_ids:
        path = Path(corpus_dir) / text_id / "pages.jsonl"
        pages = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        _, parts = locate_parts(clean_pages(pages, list(cleaning)))
        for span in parts:
            if span.article is not None:
                key = (text_id, span.article)
                if key in spans:
                    raise ValueError(f"article {span.article} repéré deux fois dans {text_id}")
                spans[key] = (span.start, span.end)
    return spans


def citable_only(search, n_chunks: int):
    """La recherche sans les dispositions non citables (D-019), retirées avant la coupe au top k.

    `n_chunks` : taille de l'index ; la recherche rend tout, on filtre, puis on coupe.
    """

    def filtered(question: str, k: int) -> list[dict]:
        return [c for c in search(question, n_chunks) if c["citable"]][:k]

    return filtered


def make_fake_search(questions: list[dict], article_spans: dict):
    """Recherche factice déterministe : sert à tester la chaîne, pas à mesurer une recherche.

    Pour la question n° i : si i est multiple de 7, rien n'est trouvé ; sinon les articles
    attendus sont placés aux rangs (i % 5) + 1, puis de deux en deux ; le reste du top k est
    du bruit (un chunk d'un autre texte, hors dispositif).
    """
    by_text = {q["question"]: (i, sorted(parse_expected(q["attendus"]))) for i, q in enumerate(questions)}

    def search(question: str, k: int) -> list[dict]:
        index, expected = by_text[question]
        placed = {}
        if index % 7 != 0:
            for j, pair in enumerate(expected):
                rank = (index % 5) + 1 + 2 * j
                if rank <= k:
                    start, end = article_spans[pair]
                    placed[rank] = {
                        "chunk_id": f"fake-{pair[0]}-{pair[1]}",
                        "score": round(1 / rank, 4),
                        "texte_id": pair[0],
                        "articles": [pair[1]],
                        "parties": ["dispositif"],
                        "start": start,
                        "end": min(end, start + 1000),
                    }
        return [
            placed.get(rank)
            or {
                "chunk_id": f"fake-noise-{rank}",
                "score": round(1 / rank, 4),
                "texte_id": "NOISE",
                "articles": [],
                "parties": ["préambule"],
                "start": 0,
                "end": 1000,
            }
            for rank in range(1, k + 1)
        ]

    return search


def _stop_if_invalid(questions: list[dict], known_pairs: set) -> None:
    """Arrête le run avec la liste des problèmes si le jeu de questions est invalide."""
    problems = validate_questions(questions, known_pairs)
    if problems:
        raise SystemExit("jeu de questions invalide :\n" + "\n".join(problems))


def main(
    argv: list[str] | None = None, embed=None, digest=None, inventory=None, reranker=None,
    unload=None, machine=None,
) -> None:  # fmt: skip
    """Point d'entrée.

    `python -m src.eval.run --fake <run_id>` : recherche factice (test de la chaîne).
    `python -m src.eval.run --dense <run_id> --hypothesis "..."` : recherche dense sur l'index
    de `--index-dir` (par défaut `indexes/bge-m3/`). `embed` (injectable) embarque la question ;
    par défaut, bge-m3 via Ollama. Avec `--hybrid`, BM25 est construit en mémoire sur les chunks de
    l'index et fusionné au dense par RRF (D-005, étape 3). Avec `--rerank`, un cross-encodeur
    local reclasse les 50 premiers candidats denses (D-018) ; `reranker` (injectable) remplace le
    vrai modèle. Avec `--rerank`, le run se fait en deux phases (ticket 08b) : les vecteurs de toutes
    les questions d'abord, puis `unload(modèle)` (injectable, par défaut `unload_ollama`) libère
    bge-m3, puis le reranker reclasse ; `--cache` garde vecteurs et scores dans `--cache-dir`.
    Avec `--citable-only`, les dispositions non citables sont retirées de chaque
    liste avant la coupe (D-019). Avec `--vocabulary`, la recherche reçoit la question complétée par
    les termes de la loi. `digest(modèle)` (injectable) relit le digest du modèle installé. `--rerun-of <run_id>` compare les empreintes à celles d'un
    run précédent et avertit de chaque différence. Écrit `experiments/<run_id>/`.
    """
    parser = argparse.ArgumentParser(description="Lance un run d'évaluation.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fake", metavar="RUN_ID", help="run factice")
    mode.add_argument("--dense", metavar="RUN_ID", help="run avec l'index dense")
    parser.add_argument("--hybrid", action="store_true",
                        help="avec --dense : ajoute BM25 (construit en mémoire) et la fusion RRF")  # fmt: skip
    parser.add_argument("--rerank", action="store_true",
                        help="avec --dense : un cross-encodeur reclasse les 50 premiers candidats denses")  # fmt: skip
    parser.add_argument("--citable-only", action="store_true",
                        help="avec --dense : retire les dispositions non citables avant la coupe (D-019)")  # fmt: skip
    parser.add_argument("--vocabulary", action="store_true",
                        help="avec --dense seul : ajoute à la question les termes de la loi (corpus/vocabulaire.csv)")  # fmt: skip
    parser.add_argument("--cache", action="store_true",
                        help="avec --dense : garde vecteurs des questions et scores du reranker sur disque")  # fmt: skip
    parser.add_argument("--cache-dir", default=ROOT / "cache")
    parser.add_argument("--hypothesis", default=None, help="obligatoire avec --dense (règle 8)")
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--index-dir", default=ROOT / "indexes" / "bge-m3")
    parser.add_argument("--rerun-of", metavar="RUN_ID", help="run dont la config sert de référence")
    parser.add_argument("--experiments-dir", default=ROOT / "experiments")
    parser.add_argument("--jeu", choices=SETS, default=None,
                        help="ne garde que les questions de ce jeu (régler sur « reglage », jamais sur « test »)")  # fmt: skip
    args = parser.parse_args(argv)
    if args.dense and not args.hypothesis:
        parser.error("--hypothesis est obligatoire avec --dense (règle 8 : prédire avant de mesurer)")
    if args.cache and not args.dense:
        parser.error("--cache s'utilise avec --dense (il garde les calculs de la recherche dense)")
    if args.hybrid and not args.dense:
        parser.error("--hybrid s'utilise avec --dense (il fusionne BM25 et la recherche dense)")
    if args.rerank and not args.dense:
        parser.error("--rerank s'utilise avec --dense (il reclasse les candidats de la recherche dense)")
    if args.citable_only and not args.dense:
        parser.error("--citable-only s'utilise avec --dense (il filtre les chunks de l'index)")
    if args.vocabulary and (not args.dense or args.hybrid or args.rerank or args.cache):
        # Une seule chose change par run ; et --rerank et --cache préparent les vecteurs des questions brutes.
        parser.error("--vocabulary s'utilise avec --dense, sans --hybrid, --rerank ni --cache")
    if args.rerank and args.hybrid:
        parser.error("--rerank et --hybrid sont exclusifs : le reranker reclasse la recherche dense seule (D-018)")  # noqa: E501
    hypothesis = args.hypothesis or FAKE_HYPOTHESIS

    questions_path = ROOT / "eval" / "questions.csv"
    corpus_dir = ROOT / "corpus" / "processed"
    questions = load_questions(questions_path)
    registry = load_registry_or_exit(inventory or ROOT / "corpus" / "inventaire.csv")
    text_ids = sorted(registry.ids())
    missing = [t for t in text_ids if not (corpus_dir / t / "pages.jsonl").exists()]
    if missing:
        raise SystemExit(f"pages.jsonl absent pour {missing} : lancer l'extraction d'abord.")
    # Un jeu invalide s'arrête ici, avant tout calcul : aucun score ne sort d'un jeu faux.
    _stop_if_invalid(questions, set(load_article_spans(corpus_dir, text_ids)))
    if any(q["jeu"] == "test" for q in questions):
        for kind, gap in type_gap_of_test_set(questions).items():
            target = TEST_SET_TARGETS[kind]
            print(f"jeu de test, {kind} : {target + gap} sur {target} (écart {gap:+d})")
    if args.jeu:
        questions = [q for q in questions if q["jeu"] == args.jeu]
        if not questions:
            raise SystemExit(f"aucune question dans le jeu {args.jeu!r}")
    run_id = args.fake or args.dense
    model = model_digest = index_sha = None
    skipped = {}
    pipeline_config = None
    bm25_config = None
    reranker_config = None
    embedding_info = None
    two_phase = bool(args.rerank)
    chunking = dict(CHUNKING)
    if args.dense:
        embed_fn = embed or ollama_embed(args.model)
        try:
            current_digest = (digest or embedding_digest)(args.model)
            if two_phase or args.cache:
                # Phase 1 : le vecteur de chaque question, une question par appel ; puis Ollama
                # libère bge-m3 (seulement s'il a servi) avant que le reranker ne se charge.
                vectors = PrecomputedEmbeddings(
                    [q["question"] for q in questions], embed_fn, args.model, current_digest,
                    DiskCache(Path(args.cache_dir) / "embeddings") if args.cache else None,
                )
                embedding_info = vectors.info
                if two_phase and any(i["source"] == "ollama" for i in embedding_info.values()):
                    (unload or unload_ollama)(args.model)
                embed_fn = vectors
            index = load_index(args.index_dir, embed_fn, args.model)
            check_fresh(index, corpus_dir, text_ids, current_digest)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        model, model_digest, chunking = args.model, index.digest, index.chunking
        index_sha = json.loads((Path(args.index_dir) / "meta.json").read_text("utf-8"))["chunks_sha"]
        skipped = index.skipped  # textes non indexés (stratégie « dispositions »)
        pipeline_config = {"retrievers": ["dense"], "fusion": "none", "reranker": "none"}
        components = {"dense": index.search}
        if args.citable_only:
            if not all("citable" in c for c in index.chunks):
                raise SystemExit("--citable-only demande un index par dispositions (clé `citable`)")
            components["dense"] = citable_only(index.search, len(index.chunks))
        if args.vocabulary:
            vocabulary = load_vocabulary()
            components["dense"] = vocabulary.wrap(components["dense"])
        if args.hybrid:
            # BM25 se construit en mémoire sur les chunks de l'index : même texte que le dense.
            bm25 = BM25Index(index.chunks)
            components["bm25"] = bm25.search
            if args.citable_only:  # les scores BM25 restent ceux de l'index entier
                components["bm25"] = citable_only(bm25.search, len(index.chunks))
            bm25_config = {"k1": bm25.k1, "b": bm25.b, "tokenization": tokenization_config()}
            pipeline_config = {
                "retrievers": ["dense", "bm25"], "fusion": "rrf", "rrf_k": RRF_K, "depth": DEPTH,
                "reranker": "none",
            }
        if args.rerank:
            if reranker is None:  # import tardif : torch ne se charge que pour ce run
                from src.retrieval.reranker import CrossEncoderReranker

                reranker = CrossEncoderReranker()
            if args.cache:
                reranker = CachedReranker(reranker, DiskCache(Path(args.cache_dir) / "rerank"))
            components[reranker.name] = reranker
            reranker_config = reranker.describe()
            pipeline_config = {
                "retrievers": ["dense"], "fusion": "none", "reranker": reranker.name,
                "rerank_depth": RERANK_DEPTH,
            }
        search = Pipeline.from_config(pipeline_config, components, k=K)
    # Mêmes pages nettoyées que celles de l'index : sinon les décalages du score sont faux.
    if chunking.get("cleaning") and chunking.get("cleaning_sha") != rules_sha():
        raise SystemExit(
            "index construit avec d'autres règles de nettoyage (cleaning_sha différent) : "
            "le reconstruire avec `python -m src.retrieval.index build --cleaning`."
        )
    spans = load_article_spans(corpus_dir, text_ids, chunking.get("cleaning", []))
    # Les attendus doivent exister aussi dans le texte nettoyé, celui sur lequel on note.
    _stop_if_invalid(questions, set(spans))
    if not args.dense:
        search = make_fake_search(questions, spans)
    config = build_config(
        run_id, questions_path, corpus_dir, text_ids,
        git_state(ROOT), tesseract_version(),
        k=K, date=datetime.date.today().isoformat(), hypothesis=hypothesis,
        chunking=chunking, pymupdf_version=pymupdf.__version__,
        embedding_model=model, embedding_digest=model_digest, inventory_sha=registry.sha256,
        reranker=reranker_config,
    )  # fmt: skip
    config["questions"] = "eval/questions.csv"  # chemin relatif : le run se relance ailleurs
    if pipeline_config:
        config["pipeline"] = pipeline_config
    if bm25_config:
        config["bm25"] = bm25_config
    if args.jeu:  # absent sans l'option : les runs existants gardent leur empreinte
        config["jeu"] = args.jeu
    if args.citable_only:  # absent sans l'option, comme `jeu`
        config["citable_only"] = True
    if args.vocabulary:  # absent sans l'option, comme `jeu`
        config["vocabulary"] = {"sha": vocabulary.sha256, "entries": len(vocabulary.entries)}
    if two_phase or args.cache:  # hors de CONFIG_KEYS : ne change ni config_sha ni diff_config
        config["execution"] = {"two_phase": two_phase, "cache": bool(args.cache)}
    experiments_dir = Path(args.experiments_dir)
    if args.rerun_of:
        old = yaml.safe_load((experiments_dir / args.rerun_of / "config.yaml").read_text("utf-8"))
        for key in diff_config(old, config):
            warnings.warn(f"{key} diffère de la config du run {args.rerun_of}", stacklevel=2)
    versions = {"index_sha": index_sha, "inventory_sha": config["inventory_sha"]}
    if skipped:  # absent des runs de la baseline : leurs versions restent identiques
        versions["skipped"] = skipped
    write_run(
        experiments_dir / run_id, config, questions, search, spans, versions=versions,
        embedding_info=embedding_info, machine=machine or machine_fingerprint(),
    )


if __name__ == "__main__":
    main()
