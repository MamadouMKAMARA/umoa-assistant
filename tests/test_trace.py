"""Tests du module commun des traces (ticket 09 : évaluation et ligne de commande)."""
from types import SimpleNamespace

from src.trace import MACHINE_PROBES, VERSION_KEYS, read_gpu_model, trace_versions


def test_trace_versions_has_the_eight_shared_keys_all_none_when_unknown():
    assert VERSION_KEYS == (
        "git_commit", "git_dirty", "index_sha", "inventory_sha", "embedding_model",
        "embedding_digest", "prompt_sha", "config_sha",
    )  # fmt: skip
    assert trace_versions() == dict.fromkeys(VERSION_KEYS)


def test_trace_versions_keeps_given_values_and_extra_keys():
    versions = trace_versions(git_commit="abc1234", llm_model="m")
    assert versions["git_commit"] == "abc1234" and versions["llm_model"] == "m"
    assert versions["index_sha"] is None


def test_trace_stage_keeps_the_source_of_a_cached_stage():
    from src.trace import trace_stage

    stage = {"name": "rerank", "duration_ms": 1.0, "candidates": [], "source": "cache"}
    assert trace_stage(stage)["source"] == "cache"
    del stage["source"]
    assert "source" not in trace_stage(stage)


def test_gpu_name_is_read_once_per_model_and_none_without_nvidia_smi():
    # nvidia-smi rend une ligne par carte ; deux cartes du même modèle donnent un seul nom.
    assert read_gpu_model(lambda *a, **k: SimpleNamespace(stdout="Carte factice P\nCarte factice P\n")) == "Carte factice P"

    def absent(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    assert read_gpu_model(absent) is None
    assert "gpu" in MACHINE_PROBES
