"""Tests de l'adaptateur de reranker (`src/retrieval/reranker.py`, ticket 08 de la phase 2).

Les tests de lots n'ont pas besoin de torch ; le test d'intégration (marqueur `reranker`)
charge le vrai modèle et est sauté s'il n'est pas dans le cache Hugging Face local.
"""
import pytest
import yaml

from src.retrieval.reranker import MODEL, REVISION, CrossEncoderReranker, score_in_batches


# Point 10. Les paires sont triées par longueur avant les lots ; l'ordre rendu est celui des candidats
def test_pairs_are_sorted_by_length_before_batching_and_scores_come_back_in_candidate_order():
    lengths = [30, 5, 20, 10, 40]
    batches = []

    def score_batch(indices):
        batches.append(list(indices))
        return [float(i) * 10 for i in indices]  # score reconnaissable : 10 x l'indice du candidat

    scores = score_in_batches(lengths, score_batch, batch_size=2)
    assert batches == [[1, 3], [2, 0], [4]]  # longueurs 5, 10 | 20, 30 | 40
    assert scores == [0.0, 10.0, 20.0, 30.0, 40.0]  # ordre des candidats, pas des lots


# Point 10, branchement : le reranker complet (sans torch) avec un faux backend
class FakeBackend:
    """Faux tokenizer + faux modèle : la longueur d'une paire est celle de son passage ; le
    score est le nombre écrit au début du passage (reconnaissable, donc vérifiable)."""

    def __init__(self):
        self.batches = []

    def lengths(self, pairs):
        return [len(text.split()) for _, text in pairs]

    def score(self, pairs):
        self.batches.append([text for _, text in pairs])
        return [float(text.split()[0]) for _, text in pairs]

    def describe(self):
        return {"device": "fake", "dtype": "fake"}


def test_each_score_goes_back_to_its_candidate_over_several_batches_of_varied_lengths():
    # 40 passages (plus de deux lots de 16) ; le passage i a 1 + (i * 7) % 13 mots, le premier est i.
    texts = [" ".join([str(i)] + ["mot"] * ((i * 7) % 13)) for i in range(40)]
    backend = FakeBackend()
    scores = CrossEncoderReranker(backend).rerank("question", texts)
    assert scores == [float(i) for i in range(40)]  # le bon score au bon candidat
    assert [len(batch) for batch in backend.batches] == [16, 16, 8]
    lengths = [len(text.split()) for batch in backend.batches for text in batch]
    assert lengths == sorted(lengths)  # lots formés après tri par longueur


def test_truncated_counts_the_pairs_longer_than_the_maximum_in_the_last_call_only():
    class Long(FakeBackend):
        def lengths(self, pairs):
            return [600 if "long" in text else 20 for _, text in pairs]

    reranker = CrossEncoderReranker(Long())
    reranker.rerank("q", ["1 long", "2", "3 long", "4"])
    assert reranker.truncated == 2
    reranker.rerank("q", ["1", "2"])
    assert reranker.truncated == 0
    assert reranker.rerank("q", []) == []


# Point 9. Intégration : le vrai modèle, chargé une seule fois pour le module (mémoire limitée)
@pytest.fixture(scope="module")
def real_reranker():
    try:
        return CrossEncoderReranker()  # local_files_only : ne télécharge rien
    except (OSError, ImportError):
        pytest.skip(f"{MODEL} absent du cache Hugging Face local")


QUESTION = "Qui doit déclarer un soupçon de blanchiment de capitaux à la CENTIF ?"
# Passages : paraphrases rédigées pour le test, pas des citations du corpus.
RELEVANT = (
    "Les organismes financiers sont tenus de déclarer à la Cellule Nationale de Traitement "
    "des Informations Financières toute somme ou opération qu'ils soupçonnent liée au "
    "blanchiment de capitaux."
)
OFF_TOPIC = "La recette de la sauce arachide demande de l'huile, des oignons et de la tomate."
LONG = " ".join(f"mot{i}" for i in range(700))  # environ 700 mots : bien au-delà de 512 tokens


@pytest.mark.reranker
def test_relevant_pair_scores_higher_than_an_off_topic_pair_with_the_real_model(real_reranker):
    scores = real_reranker.rerank(QUESTION, [OFF_TOPIC, RELEVANT])
    assert scores[1] > scores[0]
    assert real_reranker.truncated == 0  # deux passages courts : aucun tronqué


@pytest.mark.reranker
def test_a_700_word_passage_is_counted_as_truncated_and_short_ones_are_not(real_reranker):
    scores = real_reranker.rerank(QUESTION, [OFF_TOPIC, LONG, RELEVANT])
    assert real_reranker.truncated == 1
    assert len(scores) == 3  # le passage long est tout de même noté (tronqué à 512 tokens)


# Constat d'audit 4 : `describe()` entre dans la clé du cache des scores ; il porte donc une
# version du calcul, à incrémenter quand la façon de calculer les scores change.
def test_describe_carries_an_integer_code_version_for_the_score_cache_key():
    description = CrossEncoderReranker(FakeBackend()).describe()
    assert isinstance(description["code_version"], int)
    yaml.safe_dump(description)  # config.yaml s'écrit avec safe_dump


@pytest.mark.reranker
def test_describe_records_model_revision_truncation_hardware_and_library_versions(real_reranker):
    import torch
    import transformers

    description = real_reranker.describe()
    assert (description["model"], description["revision"]) == (MODEL, REVISION)
    assert (description["max_length"], description["truncation"]) == (512, "longest_first")
    assert description["device"] in ("mps", "cpu")
    assert description["dtype"] == ("float16" if description["device"] == "mps" else "float32")
    assert description["batch_size"] == 16
    assert description["torch"] == torch.__version__
    assert description["transformers"] == transformers.__version__
    # `config.yaml` est écrit avec `yaml.safe_dump` : chaque valeur doit être un type simple
    # (`torch.__version__` est un objet `TorchVersion`, que safe_dump refuse ; run du 2026-11-13).
    yaml.safe_dump(description)
