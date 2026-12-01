from rag import knowledge_base


def test_build_document_chunks(monkeypatch):
    def fake_loader(path):
        assert path == "test.txt"
        return ["第一条 内容A", "第二条 内容B"]

    monkeypatch.setattr(
        knowledge_base,
        "document_load_split_text",
        fake_loader
    )

    result = knowledge_base.build_document_chunks(
        "test.txt",
        "测试条例",
        "https://example.com/law"
    )

    assert len(result) == 2
    assert result[0] == {
        "content": "第一条 内容A",
        "title": "测试条例",
        "source_url": "https://example.com/law"
    }
    assert result[1]["content"] == "第二条 内容B"


def test_empty_document(monkeypatch):
    monkeypatch.setattr(
        knowledge_base,
        "document_load_split_text",
        lambda path: []
    )

    result = knowledge_base.build_document_chunks(
        "empty.txt",
        "测试条例",
        "https://example.com/law"
    )

    assert result == []
