
import pytest
from fastapi.testclient import TestClient

import main
from config import Settings
from dependencies import get_llm_client, get_rag_retriever


class FakeClient:
    def ask_messages(self, messages):
        return "最高偿付限额为人民币50万元。"


class FakeRetriever:
    def search(self, question):
        return [{
            "content": "最高偿付限额为人民币50万元。",
            "title": "存款保险条例",
            "source_url": "https://example.com/law",
            "score": 0.79
        }]


@pytest.fixture
def client(monkeypatch, tmp_path):
    # 避免 lifespan 读取真实金融文档
    monkeypatch.setattr(
        main,
        "build_document_chunks",
        lambda *args: []
    )

    # 避免加载真实 Embedding 模型
    monkeypatch.setattr(
        main,
        "SentenceTransformer",
        lambda *args: object()
    )

    # 避免初始化时计算文档向量
    monkeypatch.setattr(
        main,
        "FinancialRetriever",
        lambda model, documents: object()
    )

    app = main.create_app(
        Settings(
            db_path=str(tmp_path / "test.db"),
            api_key="test-key"
        )
    )

    app.dependency_overrides[get_llm_client] = (
        lambda: FakeClient()
    )
    app.dependency_overrides[get_rag_retriever] = (
        lambda: FakeRetriever()
    )

    with TestClient(app) as test_client:
        yield test_client


def test_knowledge_success(client):
    response = client.post(
        "/bank/knowledge",
        json={"question": "存款保险最高偿付限额是多少？"}
    )

    assert response.status_code == 200

    data = response.json()

    assert "50万元" in data["answer"]
    assert data["sources"][0]["title"] == "存款保险条例"


def test_knowledge_invalid_question(client):
    response = client.post(
        "/bank/knowledge",
        json={"question": ""}
    )

    assert response.status_code == 422


def test_knowledge_llm_error(client):
    class ErrorClient:
        def ask_messages(self, messages):
            raise RuntimeError("模拟模型调用失败")

    # 覆盖正常的 FakeClient
    client.app.dependency_overrides[get_llm_client] = (
        lambda: ErrorClient()
    )

    response = client.post(
        "/bank/knowledge",
        json={"question": "存款保险是什么？"}
    )

    assert response.status_code == 502
