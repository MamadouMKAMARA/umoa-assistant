"""Pipeline de recherche : une liste d'étapes qui passent des candidats (D-017, point 1).

Un candidat est un chunk enrichi de `unit_id`, de `scores` et de `ranks` : une entrée par
étape déjà passée. Les composants (recherche dense, plus tard BM25, fusion, reranker) sont
injectés par nom ; le pipeline lui-même ne connaît aucun modèle.
"""
import time

from src.retrieval.fusion import RRF_K, rrf

DEPTH = 50  # candidats demandés à chaque recherche avant la fusion
RERANK_DEPTH = 50  # candidats denses (le réservoir) que le reranker reclasse
FUSIONS = ("rrf",)


class Pipeline:
    """Étapes de recherche construites depuis la configuration.

    `retrievers` : dictionnaire nom -> `search(question, k) -> list[dict]` (chunks avec `score`).
    `clock` : horloge en secondes (injectable pour les tests).
    `fusion` : `None` (une seule recherche) ou `"rrf"` (plusieurs recherches fusionnées par
    rang, constante `rrf_k`) ; avec une fusion, chaque recherche rend `depth` candidats et la
    fusion en garde `k`.
    """

    def __init__(
        self, retrievers: dict, k: int = 10, clock=time.perf_counter,
        fusion: str | None = None, rrf_k: int = RRF_K, depth: int = DEPTH,
        reranker=None, rerank_depth: int = RERANK_DEPTH,
    ):  # fmt: skip
        self.retrievers = retrievers
        self.k = k
        self.clock = clock
        self.fusion = fusion
        self.rrf_k = rrf_k
        self.depth = depth
        self.reranker = reranker
        self.rerank_depth = rerank_depth

    @classmethod
    def from_config(
        cls, config: dict, components: dict, clock=time.perf_counter, k: int | None = None
    ) -> "Pipeline":
        """Construit le pipeline depuis `{retrievers: [...], fusion, reranker}`.

        `k` (nombre de candidats gardés) est celui de `retrieval.k` de la config du run ;
        à défaut, `config["k"]`, puis 10.

        Une étape inconnue ou pas encore disponible lève ValueError. `fusion` vaut `none`
        (une seule recherche) ou `rrf` (au moins deux, avec `rrf_k` et `depth`) ; `reranker`
        vaut `none` (ou `None`) ou le nom d'un reranker injecté (`rerank_depth` candidats denses,
        50 par défaut, au moins `k`) ; il n'est pas combinable avec une fusion (D-018).
        """
        names = config["retrievers"]
        for name in names:
            if name not in components:
                raise ValueError(f"étape de recherche {name!r} inconnue ou non disponible")
        fusion = config.get("fusion") or "none"
        if fusion != "none" and fusion not in FUSIONS:
            raise ValueError(f"étape fusion {fusion!r} inconnue (parmi {FUSIONS})")
        if len(names) > 1 and fusion == "none":
            raise ValueError(
                f"étape de recherche : {len(names)} retrievers demandés sans fusion "
                "(ticket 07 : fusion `rrf` requise)"
            )
        if len(names) == 1 and fusion != "none":
            raise ValueError(f"étape fusion {fusion!r} : elle demande au moins deux retrievers")
        if not names:
            raise ValueError("étape de recherche : aucun retriever demandé")
        k = config.get("k", 10) if k is None else k
        reranker_name = config.get("reranker") or "none"
        reranker = None
        rerank_depth = config.get("rerank_depth", RERANK_DEPTH)
        if reranker_name != "none":
            if fusion != "none":
                raise ValueError(
                    f"étape reranker {reranker_name!r} avec la fusion {fusion!r} : "
                    "le reranker reclasse la recherche dense seule (D-018)"
                )
            if reranker_name not in components:
                raise ValueError(f"étape reranker {reranker_name!r} inconnue ou non disponible")
            if type(rerank_depth) is not int:  # ni null, ni texte, ni booléen
                raise ValueError(
                    f"étape reranker : rerank_depth doit être un entier, reçu {rerank_depth!r}"
                )
            if rerank_depth < k:
                raise ValueError(f"étape reranker : rerank_depth ({rerank_depth}) < k ({k})")
            reranker = components[reranker_name]
        return cls(
            {name: components[name] for name in names}, k, clock,
            None if fusion == "none" else fusion,
            config.get("rrf_k", RRF_K), config.get("depth", DEPTH),
            reranker, rerank_depth,
        )  # fmt: skip

    def run(self, question: str, k: int | None = None) -> dict:
        """Passe toutes les étapes ; rend `{"candidates": [...], "stages": [...]}`.

        `stages` liste, dans l'ordre du pipeline, `{name, candidates, duration_ms}` pour
        chaque étape ; `candidates` est la sortie de la dernière. Un composant rend ses chunks
        du meilleur au moins bon : le rang est la position, donc à score égal l'ordre du
        composant est conservé (la recherche dense trie de façon stable).

        Avec un reranker, la recherche dense rend `rerank_depth` candidats (le réservoir) ; le
        reranker les note tous et le pipeline en garde les `k` meilleurs. L'étape `rerank` porte
        `truncated` : le nombre de candidats **du réservoir** (les N reçus, pas les k gardés)
        dont le texte a dépassé la longueur maximale du modèle.
        """
        k = self.k if k is None else k
        if self.fusion:
            return self._run_fused(question, k)
        ((name, search),) = self.retrievers.items()
        depth = self.rerank_depth if self.reranker else k
        start = self.clock()
        chunks = search(question, depth)[:depth]
        duration_ms = (self.clock() - start) * 1000
        candidates = [
            {
                **chunk,
                # Un chunk de disposition porte son `unit_id` ; la baseline n'en a pas.
                "unit_id": chunk.get("unit_id", chunk["chunk_id"]),
                "scores": {name: chunk["score"]},
                "ranks": {name: rank},
            }
            for rank, chunk in enumerate(chunks, start=1)
        ]
        stage = {"name": name, "candidates": candidates, "duration_ms": duration_ms}
        stages = [stage]
        if self.reranker:
            start = self.clock()
            scores = self.reranker.rerank(question, [c["texte"] for c in candidates])
            duration_ms = (self.clock() - start) * 1000
            order = sorted(range(len(candidates)), key=lambda i: -scores[i])  # tri stable
            candidates = [
                {
                    **candidates[i],
                    "score": scores[i],
                    "scores": {**candidates[i]["scores"], "rerank": scores[i]},
                    "ranks": {**candidates[i]["ranks"], "rerank": rank},
                }
                for rank, i in enumerate(order[:k], start=1)
            ]
            stages.append(
                {
                    "name": "rerank", "candidates": candidates, "duration_ms": duration_ms,
                    # Tronqués parmi les N candidats du réservoir, pas parmi les k gardés (point 11).
                    "truncated": self.reranker.truncated,
                    # « cache » si les scores viennent d'un cache disque (ticket 08b).
                    "source": getattr(self.reranker, "source", "model"),
                }
            )
        return {"candidates": candidates, "stages": stages}

    def __call__(self, question: str, k: int | None = None) -> list[dict]:
        """Les k meilleurs candidats, du meilleur au moins bon (la fonction de recherche)."""
        return self.run(question, k)["candidates"]

    def _run_fused(self, question: str, k: int) -> dict:
        """Chaque recherche rend `depth` candidats ; la fusion RRF en garde `k`.

        Un candidat final porte `scores` et `ranks` pour chaque recherche et pour `fused` ;
        la valeur est `None` quand la recherche n'a pas rendu ce chunk.
        """
        stages = []
        lists = {}
        for name, search in self.retrievers.items():
            start = self.clock()
            chunks = search(question, self.depth)[: self.depth]
            duration_ms = (self.clock() - start) * 1000
            lists[name] = chunks
            candidates = [
                {
                    **chunk,
                    "unit_id": chunk.get("unit_id", chunk["chunk_id"]),
                    "scores": {name: chunk["score"]},
                    "ranks": {name: rank},
                }
                for rank, chunk in enumerate(chunks, start=1)
            ]
            stages.append({"name": name, "candidates": candidates, "duration_ms": duration_ms})
        start = self.clock()
        fused = rrf(lists, self.rrf_k)[:k]
        duration_ms = (self.clock() - start) * 1000
        found = {
            name: {c["chunk_id"]: (rank, c["score"]) for rank, c in enumerate(chunks, start=1)}
            for name, chunks in lists.items()
        }
        candidates = []
        for rank, chunk in enumerate(fused, start=1):
            scores = {name: found[name].get(chunk["chunk_id"], (None, None))[1] for name in lists}
            ranks = {name: found[name].get(chunk["chunk_id"], (None, None))[0] for name in lists}
            candidates.append(
                {
                    **chunk,
                    "unit_id": chunk.get("unit_id", chunk["chunk_id"]),
                    "scores": {**scores, "fused": chunk["score"]},
                    "ranks": {**ranks, "fused": rank},
                }
            )
        stages.append({"name": "fused", "candidates": candidates, "duration_ms": duration_ms})
        return {"candidates": candidates, "stages": stages}
