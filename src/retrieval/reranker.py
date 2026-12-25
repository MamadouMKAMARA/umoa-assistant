"""Reranker : cross-encodeur local qui note chaque paire (question, passage) (ticket 08, D-018).

Le pipeline ne connaît que l'interface `rerank(question, texts) -> list[float]` et l'attribut
`truncated`. Les imports de torch et de transformers se font dans le constructeur : les tests
qui n'utilisent que les fonctions pures de ce module n'en dépendent pas.
"""


def score_in_batches(lengths: list[int], score_batch, batch_size: int) -> list[float]:
    """Note les candidats par lots de longueurs voisines ; rend les scores dans l'ordre reçu.

    `lengths` : longueur en tokens de chaque paire. Les paires sont triées par longueur
    croissante avant la découpe en lots, pour limiter le remplissage (padding) inutile.
    `score_batch(indices)` rend un score par indice du lot, dans l'ordre de `indices`.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    scores = [0.0] * len(lengths)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        for index, score in zip(indices, score_batch(indices), strict=True):
            scores[index] = score
    return scores


MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"  # snapshot du cache Hugging Face
MAX_LENGTH = 512  # tokens de la paire (question + passage) ; au-delà, le passage est coupé
BATCH_SIZE = 16
# À INCRÉMENTER dès que le calcul des scores change sans toucher au reste de `describe()` (tri par
# longueur dans `score_in_batches`, ordre de la paire (question, texte), taille ou découpe des
# lots...) : en fp16 les lots changent les scores, et `describe()` entre dans la clé du cache.
CODE_VERSION = 1
TRUNCATION = "longest_first"  # stratégie de troncature de `transformers` (coupe le plus long)


class TorchBackend:
    """Tokenizer et modèle réels (torch, transformers) ; le seul morceau qui les importe.

    Le modèle vient du cache Hugging Face local (`local_files_only=True` : rien n'est
    téléchargé ; `OSError` s'il est absent). Calcul en fp16 sur le GPU Apple (MPS) s'il est
    disponible, sinon en fp32 sur le CPU.
    """

    def __init__(self):
        import torch
        import transformers

        self._torch = torch
        mps = torch.backends.mps.is_available()
        self.device = "mps" if mps else "cpu"
        self.dtype = "float16" if mps else "float32"
        options = {"revision": REVISION, "local_files_only": True}
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, **options)
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            MODEL, dtype=torch.float16 if mps else torch.float32, **options
        )
        self._model = model.to(self.device).eval()
        # `str()` : `torch.__version__` est un `TorchVersion`, que `yaml.safe_dump` refuse.
        self._versions = {
            "torch": str(torch.__version__), "transformers": str(transformers.__version__),
        }  # fmt: skip

    def describe(self) -> dict:
        return {"device": self.device, "dtype": self.dtype, **self._versions}

    def lengths(self, pairs: list[tuple[str, str]]) -> list[int]:
        """Longueur en tokens de chaque paire, avant toute troncature."""
        return [len(ids) for ids in self._tokenizer(pairs, truncation=False)["input_ids"]]

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Un score (logit) par paire ; la paire est tronquée à `MAX_LENGTH` tokens."""
        batch = self._tokenizer(
            pairs, padding=True, truncation=TRUNCATION, max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)  # fmt: skip
        with self._torch.no_grad():
            logits = self._model(**batch).logits.view(-1).float()
        return logits.cpu().tolist()


class CrossEncoderReranker:
    """Cross-encodeur `bge-reranker-v2-m3` : un score par paire (question, passage).

    `backend` (injectable, pour les tests) fournit `lengths(pairs)`, `score(pairs)` et
    `describe()` ; par défaut, `TorchBackend` charge le vrai modèle. `truncated` compte, pour
    le dernier appel, les paires du réservoir (les N candidats reçus, pas les k gardés
    ensuite) qui dépassent `MAX_LENGTH` tokens : leur fin n'est pas lue par le modèle.
    """

    name = "bge-reranker-v2-m3"  # nom du composant dans `pipeline.reranker`
    model_name = MODEL
    revision = REVISION
    max_length = MAX_LENGTH
    batch_size = BATCH_SIZE

    def __init__(self, backend=None):
        self._backend = backend or TorchBackend()
        self.truncated = 0

    def describe(self) -> dict:
        """Ce que `config.yaml` enregistre : modèle, révision, troncature, matériel, versions, version du code de calcul."""
        return {
            "model": self.model_name, "revision": self.revision, "max_length": self.max_length,
            "truncation": TRUNCATION, "batch_size": self.batch_size,
            "code_version": CODE_VERSION,
            **self._backend.describe(),
        }  # fmt: skip

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        """Un score par texte, dans l'ordre reçu (plus grand = plus pertinent)."""
        pairs = [(question, text) for text in texts]
        lengths = self._backend.lengths(pairs) if pairs else []
        self.truncated = sum(1 for n in lengths if n > MAX_LENGTH)
        return score_in_batches(
            lengths, lambda indices: self._backend.score([pairs[i] for i in indices]), BATCH_SIZE
        )
