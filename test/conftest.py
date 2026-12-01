import pytest


@pytest.fixture
def stub_embedding_model(monkeypatch):
    """Keep app startup tests independent of the Hugging Face model cache."""
    import main

    class StubEmbeddingModel:
        def encode(self, texts):
            if isinstance(texts, str):
                return [1.0, 0.0]
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(main, "SentenceTransformer", lambda _: StubEmbeddingModel())
