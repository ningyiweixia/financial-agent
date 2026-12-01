import pytest

from rag.embedding_retriever import FinancialRetriever


class FakeEmbeddingModel:

    def encode(self, texts):
        if isinstance(texts, list):
            return [
                [1.0, 0.0],
                [0.0, 1.0]
            ]

        return [1.0, 0.0]


DOCUMENTS = [
    {
        "title": "法规A",
        "source_url": "url_A",
        "content": "相关文档"
    },
    {
        "title": "法规B",
        "source_url": "url_B",
        "content": "无关文档"
    }
]


def test_filter_documents():
    retriever = FinancialRetriever(
        FakeEmbeddingModel(),
        DOCUMENTS,
        min_score=0.53
    )

    results = retriever.search("测试问题")

    assert len(results) == 1
    assert results[0]["title"] == "法规A"
    assert results[0]["score"] == 1.0


def test_empty_documents():
    retriever = FinancialRetriever(
        FakeEmbeddingModel(),
        []
    )

    assert retriever.search("测试问题") == []


@pytest.mark.parametrize("min_score", [-1.1, 1.1])
def test_invalid_min_score(min_score):
    with pytest.raises(ValueError):
        FinancialRetriever(
            FakeEmbeddingModel(),
            DOCUMENTS,
            min_score=min_score
        )
