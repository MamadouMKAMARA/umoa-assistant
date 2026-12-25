# Expériences

Un dossier par **run** : une exécution complète de l'évaluation sur `eval/questions.csv` avec une configuration donnée. Décision : D-010 dans [`../docs/decisions.md`](../docs/decisions.md).

Le journal des prédictions n'est pas publié ; les notes de chaque run comparent le résultat à la prédiction quand il y en a une.

## Construire l'index d'un run

- `python -m src.retrieval.index build` : index de la baseline (chunks de taille fixe) dans `indexes/bge-m3/`.
- `python -m src.retrieval.index build --chunking dispositions` : un chunk par article, annexe ou préambule (ticket 03, D-015) dans `indexes/bge-m3-dispositions/`, sans toucher à la baseline. Un texte dont le nombre d'articles repérés diffère de `nb_articles` n'est pas indexé : le message de construction le nomme, et `meta.json` le consigne sous `skipped: {texte_id: rapport}` (clé absente s'il n'y en a pas), repris dans les `versions` de la trace. Un chunk de plus de 8 000 caractères est signalé à la construction (LBC-01 art. 2, environ 29 000, jusqu'au ticket 04). `meta.json` porte `chunking: {"strategy": "dispositions"}`, à reprendre dans `config.yaml`. Dans cet index, le `unit_id` des candidats est celui de la disposition (`LBC-03:art-12`), le `chunk_id` porte le suffixe (`LBC-03:art-12#1`) ; dans la baseline, les deux sont égaux.

## Structure

```
experiments/
  AAAA-MM-JJ-<sujet>/      ex. 2026-11-20-baseline-naive
    config.yaml            ← versionné : tout ce qu'il faut pour relancer le run
    metrics.json           ← versionné : scores globaux et par type de question
    notes.md               ← versionné : 3 à 5 lignes, ce qu'on a appris
    per_question.csv       ← non versionné : une ligne par question, régénérable
    traces.jsonl           ← non versionné : trace v2 (chunks, versions, étapes) de chaque question
```

Règles :

- **Un run ne se modifie pas.** Pour corriger ou relancer, créer un nouveau dossier (suffixe `-v2`).
- **Le run est produit par le script d'évaluation**, pas écrit à la main ; seul `notes.md` est rédigé.
- **Un run se relance** : `config.yaml` contient le commit git et toutes les options. Si le code avait des modifications non commitées, le noter (`git_dirty: true`, qui compte aussi les fichiers non suivis, sauf dans `experiments/`) ; un run qui sert à une décision doit être fait sur un code commité.
- **Les comparaisons avant/après** (règle 2) se font entre deux dossiers de run, sur le même jeu de questions (`questions_sha` identique).

## `config.yaml`

```yaml
run_id: 2026-11-20-baseline-naive
date: 2026-11-20
hypothesis: "Point de référence : découpage fixe + recherche vectorielle"
git_commit: <sha court>
git_dirty: false
questions: eval/questions.csv
questions_sha: <empreinte du fichier>
corpus: [LBC-01, LBC-02, LBC-03, LBC-04, LBC-05, LBC-06]
corpus_sha: {LBC-01: <empreinte de pages.jsonl>, ...}
inventory_sha: <empreinte de corpus/inventaire.csv>   # le registre des textes (D-016)
extraction: {tool: pymupdf, ocr: tesseract <version>, min_chars: 50}
chunking: {strategy: fixed, size: 1000, overlap: 200}
retrieval: {type: dense, embedding_model: bge-m3, embedding_digest: <digest Ollama>, k: 10}
pipeline: {retrievers: [dense], fusion: none, reranker: none}   # phase 2 : étapes de la recherche
reranker: none
generation: none        # la phase 1 mesure la recherche seule
```

`pipeline` (phase 2, D-017 point 1) décrit la recherche comme une liste d'étapes : `retrievers` (`dense`, `bm25`), `fusion` et `reranker` (`reranker` vaut `none` tant que le ticket 08 n'est pas fait ; une autre valeur est refusée). Une étape absente de cette liste n'apparaît ni dans les scores, ni dans `by_stage`. Il n'y a qu'un `k` : celui de `retrieval.k`. Avec un seul retriever, `fusion` vaut `none`. Avec plusieurs (phase 2, ticket 07), la configuration est `{retrievers: [dense, bm25], fusion: rrf, rrf_k: 60, depth: 50, reranker: none}` : chaque recherche rend `depth` candidats, la fusion par rang (RRF, constante `rrf_k`) en garde `k`, et `by_stage` a les clés `dense`, `bm25` et `fused` ; deux retrievers sans `fusion: rrf`, ou une fusion inconnue, sont refusés. Un run avec BM25 ajoute à `config.yaml` la clé `bm25: {k1, b, tokenization}` (casse, accents, découpe, nombre et empreinte des mots vides, stemming) ; `diff_config` la signale, avec `pipeline`. Le run factice (`type: fake`) passe par le même pipeline avec une étape nommée `fake` : son `by_stage` a la clé `fake`.

## `metrics.json`

```json
{
  "n_questions": 30,
  "n_scored": 28,
  "global": {"n": 28, "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0},
  "by_type": {
    "simple": {"n": 9, "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0}
  },
  "by_difficulty": {
    "facile": {"n": 7, "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0}
  },
  "by_stage": {
    "dense": {"n": 28, "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0}
  },
  "search_ms": {"median": 0.0, "p95": 0.0},
  "indulgences": {"thin_hits": 0, "thin_hit_chars": 100, "non_dispositif_slots": 0}
}
```

`n_questions` est le nombre de questions du jeu (30) ; `n_scored` celui des questions notées (28). Les questions de type `refus` (sans article attendu : Q025 et Q030) sont exclues du recall et du MRR, donc de tous les `n` (par exemple `facile` vaut 7, pas 8) ; elles figurent dans `per_question.csv` et `traces.jsonl` avec des scores vides, et seront mesurées par le taux de refus correct quand la génération arrivera.

`by_stage` (phase 2) donne recall@5, recall@10 et MRR **après chaque étape** du pipeline, dans l'ordre des étapes ; avec la seule étape dense, il est égal à `global`. Il sert à voir quelle étape améliore ou dégrade la recherche.

Depuis le ticket 05 de la phase 3, `metrics.json` porte aussi `by_niveau` et `by_origine` (même forme que `by_type` ; une valeur absente va dans la classe « (vide) »), `latency_ms` (p50, p95 et `n` pour chaque étape présente) et `machine` (puce, mémoire, système, versions d'Ollama et de Python). Les runs plus anciens n'ont pas ces clés.

`search_ms` donne la médiane et la P95 de la durée d'une recherche (une durée par question, refus compris), en millisecondes. La P95 est au **rang le plus proche** : on trie les `n` durées et on prend celle de rang ⌈0,95 × n⌉, sans interpolation (20 durées de 1 à 20 ms : médiane 10,5, P95 19). Ces valeurs dépendent de la machine : deux runs identiques n'ont pas les mêmes, et `search_ms` n'entre pas dans la comparaison avant/après des scores.

Le bloc `indulgences` (D-014) mesure ce que le recall laisse passer, sur les questions notées :

- `thin_hit_chars` : le seuil utilisé (100, récit 40 de la spec) ;
- `thin_hits` : nombre d'articles attendus « trouvés » dans le top 10 dont le meilleur chunk partage moins de 100 caractères avec l'article (trouvé par son seul bord, ou par son en-tête) ;
- `non_dispositif_slots` : nombre de places du top 10 occupées par des chunks dont `parties` ne contient pas `dispositif` (préambule ou annexe seuls).

## `per_question.csv`

Run de réponse (`src.eval.answers`) : `id`, `type_question`, `a_refuser`, `refus`, `motif`, `marqueurs`, `marqueurs_valides`, puis depuis D-049 `sources_citees`, `sources_exactes`, `abroge_non_signale` et `reponse_mixte`. Dans la section `reponse` de `metrics.json`, `sources_citees`, `sources_exactes`, `part_citations_exactes` et `reponses_mixtes` portent sur les seules questions à répondre (28), `abroge_non_signale` sur toutes les réponses gardées. `refus_par_motif` regroupe les détails de « JSON invalide ».

Run de recherche (`src.eval.run`) :

Une ligne par question : `id`, `type_question`, `difficulte`, `attendus` (couples `texte_id:article`), `trouves@10` (couples retrouvés dans les 10 premiers chunks), `recall@5`, `recall@10`, `first_hit_rank` (rang du premier bon chunk, vide si absent), `first_losing_stage` (phase 2 : la première étape du pipeline, dans l'ordre, dont le top 10 ne contient pas un couple attendu ; vide si toutes les étapes les gardent tous, et vide pour les questions de refus). Avec la seule étape dense, la colonne vaut `dense` ou vide. Quand le pipeline a une étape `fused` (recherche hybride), les recherches tournent en parallèle et la règle change : vide si le top 10 fusionné contient tous les couples attendus ; sinon, pour chaque couple manquant, `retrievers` si aucune recherche ne l'a dans son top 10, `fused` si l'une l'avait ; la colonne vaut `fused` dès qu'un couple manquant est de ce second type, `retrievers` sinon. Sans étape `fused`, c'est la règle précédente (première étape qui perd).

## `traces.jsonl` (non versionné)

Une ligne par question, en **version 2** (`schema_version: 2`, D-017 point 5), sur-ensemble de la trace de la phase 1 :

```json
{
  "schema_version": 2,
  "versions": {"git_commit": "…", "index_sha": "…", "inventory_sha": "…",
               "embedding_model": "bge-m3", "embedding_digest": "…",
               "prompt_sha": null, "config_sha": "…", "git_dirty": false},
  "id": "Q001",
  "chunks": [{"chunk_id": "…", "score": 0.0, "texte_id": "LBC-01", "articles": [2],
              "parties": ["dispositif"], "shared_chars": {"LBC-01:2": 0}}],
  "stages": [{"name": "dense", "duration_ms": 0.0,
              "candidates": [{"chunk_id": "…", "unit_id": "…",
                              "texte_id": "LBC-01", "articles": [2],
                              "scores": {"dense": 0.0}, "ranks": {"dense": 1}}]}]
}
```

- `id` et `chunks` sont **ceux de la trace v1**, inchangés : les 10 premiers chunks, dans l'ordre, avec le nombre de caractères partagés avec chaque article attendu (mesure des indulgences de D-014).
- `versions` : de quoi savoir avec quoi la ligne a été produite. `index_sha` est l'empreinte de `chunks.jsonl` (`chunks_sha` de `meta.json`) ; `inventory_sha` celle de `corpus/inventaire.csv` ; `prompt_sha` vaut `null` tant qu'il n'y a pas de génération ; `git_dirty` reprend celui de `config.yaml`. `config_sha` est le SHA-256 du JSON (clés triées, `ensure_ascii=False`) des seules clés `questions_sha`, `inventory_sha`, `corpus`, `corpus_sha`, `extraction`, `chunking`, `retrieval`, `pipeline`, `bm25`, `reranker` et `generation` de `config.yaml` : `run_id`, `date`, `hypothesis`, `git_commit` et `git_dirty` en sont exclus, car ils changent à chaque run sans changer la configuration.
- `stages` : pour chaque étape, ses candidats avec leur identité (`chunk_id`, `unit_id`, `texte_id`, `articles`), leurs scores et leurs rangs, et sa durée en ms (toujours mesurée, jamais nulle). C'est le point de départ de l'analyse des échecs (`rag-diagnose`) : on y voit à quelle étape un article attendu apparaît ou disparaît.

## Comparer deux runs

```
python -m src.eval.compare RUN_A RUN_B [--seed 0] [--n-boot 10000]
```

`RUN_A` est le run de référence, `RUN_B` le run à juger : l'écart est **B − A**. La commande lit `per_question.csv` des deux dossiers (régénérez-le s'il manque) et refuse deux runs aux questions ou aux `attendus` différents. Les questions de refus sont exclues. Règles : D-037 et D-043.

Pour chacune des trois métriques (`recall@5`, `recall@10`, `reciprocal_rank` dont la moyenne est le MRR), le résultat contient :

| Champ | Sens |
| --- | --- |
| `delta` | Écart moyen B − A sur les questions notées ; positif : B fait mieux |
| `ci_low`, `ci_high` | Bornes de l'intervalle de confiance à 95 % de l'écart (bootstrap apparié : mêmes questions tirées pour A et B) |
| `p_value` | Valeur p du test des signes exact bilatéral, calculée sur les questions gagnées et perdues |
| `won`, `lost` | Identifiants des questions où B fait mieux, ou moins bien, que A ; les égalités ne comptent pas |
| `conclusion` | « différence démontrée » seulement si l'intervalle exclut 0 **et** `p_value` < 0,05 ; sinon « pas de différence démontrée » |

Le résultat porte aussi `n_questions` (questions notées), `seed` (graine, pour retrouver le même intervalle) et `n_boot` (nombre de tirages). Le texte affiché donne une ligne par métrique, par exemple « écart +0,050, IC95 % [+0,010 ; +0,090] -> différence démontrée (p = 0,039 ; gagnées 8, perdues 1) », suivie de la liste des questions gagnées et perdues. Chiffres de cet exemple : illustration du format, pas une mesure.

### Deux runs de réponse

La même commande compare deux runs de `src.eval.answers` (reconnus aux colonnes `a_refuser` et `refus`). Elle refuse un mélange avec un run de recherche, et deux runs aux questions ou aux `a_refuser` différents. L'écart reste **B − A**, mais **une baisse est un gain** ; `won` contient les questions refusées en A et répondues en B.

| Champ | Sens |
| --- | --- |
| `metrics.refus_a_tort` | Refus (oui ou non) sur les seules questions à répondre ; mêmes champs que ci-dessus |
| `metrics.refus_ou_mixte` | Refus ou réponse mixte (D-049) ; présent seulement si les deux `per_question.csv` ont la colonne `reponse_mixte`. « Gagnée » : refusée ou mixte en A, ni l'un ni l'autre en B |
| `rate_a`, `rate_b` | Dans chaque métrique : `count`, `n`, `rate`, et `ci_low`, `ci_high` (intervalle de Wilson à 95 % du taux du run, et non de l'écart) |
| `warnings` | D-020, lu dans `machine` de `metrics.json` : matériel différent (famille de système `macOS`/`Linux`, ou carte `gpu`, à défaut `cpu_model`), puce non renseignée, ou empreinte absente ; la comparaison a lieu quand même |

`n_questions` est ici le nombre de questions à répondre. L'empreinte note la carte graphique (`gpu`) depuis le 22 décembre 2026.

## `notes.md`

```markdown
# <run_id>

- Prédit : <score> ; obtenu : <score>
- Ce qui marche :
- Ce qui échoue, et sur quels types de questions :
- Prochaine expérience :
```
