
from rag.rag_service import answer_with_knowledge


class FakeClient:
    def __init__(self):
        self.called = False
        self.messages = None

    def ask_messages(self, messages):
        self.called = True
        self.messages = messages
        return "最高偿付限额为人民币50万元。"


def test_rag_with_documents():
    client = FakeClient()

    documents = [{
        "content": "最高偿付限额为人民币50万元。",
        "title": "存款保险条例",
        "source_url": "https://example.com/law",
        "score": 0.79
    }]

    def fake_retriever(question):
        assert question == "存款保险最高偿付限额是多少？"
        return documents

    result = answer_with_knowledge(
        "存款保险最高偿付限额是多少？",
        client,
        fake_retriever
    )

    assert client.called is True
    assert result["answer"] == "最高偿付限额为人民币50万元。"
    assert result["sources"][0]["title"] == "存款保险条例"
    assert result["sources"][0]["source_url"] == "https://example.com/law"
    assert client.messages[0]["role"] == "system"
    assert "50万元" in client.messages[1]["content"]


def test_rag_without_documents():
    client = FakeClient()

    def fake_retriever(question):
        return []

    result = answer_with_knowledge(
        "银行卡如何挂失？",
        client,
        fake_retriever
    )

    assert client.called is False
    assert result["sources"] == []
    assert "无法回答" in result["answer"]
