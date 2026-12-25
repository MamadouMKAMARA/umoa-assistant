"""Aides communes aux tests de réponse."""

import pytest

ENVELOPE_KEYS = {"trace_id", "module", "refus", "texte", "affirmations", "sources", "verification"}


def ollama_has_qwen() -> bool:
    """Vrai si Ollama répond et que `qwen2.5:3b` est installé."""
    try:
        import ollama

        client = ollama.Client()
        try:
            return any(m.model in {"qwen2.5:3b", "qwen2.5:3b:latest"} for m in client.list().models)
        finally:
            client._client.close()  # évite le ResourceWarning (socket non fermé)
    except Exception:
        return False


FAKE_MACHINE = {"cpu_model": "puce factice", "memory_gb": 8.0, "os": "os-factice",
                "ollama_version": None, "python_version": "3.0.0"}  # fmt: skip


@pytest.fixture(autouse=True)
def no_real_machine_probe(monkeypatch):
    """Aucun test unitaire n'interroge la vraie machine (sysctl, ollama) : empreinte factice."""
    monkeypatch.setattr("src.eval.run.machine_fingerprint", lambda *a, **k: dict(FAKE_MACHINE))
    monkeypatch.setattr("src.eval.answers.machine_fingerprint", lambda *a, **k: dict(FAKE_MACHINE))
