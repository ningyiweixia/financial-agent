import json
import sqlite3
import pytest

from types import SimpleNamespace
from fastapi.testclient import TestClient

import main
from main import create_app
from config import Settings
from dependencies import get_llm_client


class FakeClient:

    def __init__(
        self,
        arguments,
        tool_name="query_loan_status"
    ):
        self.arguments = arguments
        self.tool_name = tool_name

    def ask_with_tools(self, question, tools, instructions=None):
        tool_names = {tool["name"] for tool in tools}

        assert tool_names == {
            "check_materials",
            "query_loan_status",
            "search_financial_knowledge"
        }

        return SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="function_call",
                    name=self.tool_name,
                    arguments=json.dumps(
                        self.arguments,
                        ensure_ascii=False
                    ),
                    call_id="call_001"
                )
            ]
        )

    def continue_after_tools(
        self,
        question,
        first_response,
        tool_outputs,
        instructions=None
    ):
        assert len(tool_outputs) == 1

        assert tool_outputs[0]["call_id"] == "call_001"

        return tool_outputs[0]["output"]

@pytest.fixture
def client(tmp_path, monkeypatch):

    db_path = str(tmp_path / "loan_test.db")

    settings = Settings(
        db_path=db_path,
        api_key="fake-key"
    )

    # 本轮不测试 RAG，跳过相关初始化
    monkeypatch.setattr(
        main,
        "build_document_chunks",
        lambda *args, **kwargs: []
    )

    monkeypatch.setattr(
        main,
        "SentenceTransformer",
        lambda *args, **kwargs: None
    )

    monkeypatch.setattr(
        main,
        "FinancialRetriever",
        lambda *args, **kwargs: None
    )

    app = create_app(settings)

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()

def test_loan_status_success(client):

    client.app.dependency_overrides[get_llm_client] = (
        lambda: FakeClient(
            {"application_id": "LN1001"}
        )
    )

    response = client.post(
        "/bank/agent",
        json={"question": "查询LN1001贷款进度"}
    )

    assert response.status_code == 200

    result = json.loads(response.json()["answer"])

    assert result["found"] is True
    assert result["application_id"] == "LN1001"
    assert result["status"] == "审核中"


def test_loan_status_not_found(client):

    client.app.dependency_overrides[get_llm_client] = (
        lambda: FakeClient(
            {"application_id": "LN8888"}
        )
    )

    response = client.post(
        "/bank/agent",
        json={"question": "查询LN8888贷款进度"}
    )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "未查询到该贷款申请记录。",
        "sources": [],
    }

@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"application_id": ""},
        {
            "application_id": "LN1001",
            "extra": "非法参数"
        }
    ]
)
def test_invalid_loan_arguments(client, arguments):

    client.app.dependency_overrides[get_llm_client] = (
        lambda: FakeClient(arguments)
    )

    response = client.post(
        "/bank/agent",
        json={"question": "查询贷款进度"}
    )

    assert response.status_code == 502

    assert response.json()["detail"] == (
        "Agent工具调用处理失败"
    )

def test_loan_database_error(client, monkeypatch):

    def broken_query(application_id):
        raise sqlite3.OperationalError("模拟数据库故障")

    monkeypatch.setattr(
        client.app.state.loan_store,
        "get_application",
        broken_query
    )

    client.app.dependency_overrides[get_llm_client] = (
        lambda: FakeClient(
            {"application_id": "LN1001"}
        )
    )

    response = client.post(
        "/bank/agent",
        json={"question": "查询LN1001贷款进度"}
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "业务数据库查询失败"
    )

def test_check_materials_still_works(client):

    client.app.dependency_overrides[get_llm_client] = (
        lambda: FakeClient(
            arguments={
                "business_type": "个人贷款申请",
                "provided_materials": [
                    "身份证",
                    "收入证明"
                ]
            },
            tool_name="check_materials"
        )
    )

    response = client.post(
        "/bank/agent",
        json={"question": "检查贷款申请材料"}
    )

    assert response.status_code == 200

    result = json.loads(response.json()["answer"])

    assert result["is_complete"] is False

    assert "征信授权书" in result["missing_materials"]
