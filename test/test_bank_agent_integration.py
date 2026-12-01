import json
import pytest

from types import SimpleNamespace
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bank_agent_router import bank_router
from dependencies import (
    get_llm_client,
    get_loan_store,
    get_rag_retriever
)
from sqlite_loan_store import SQLiteLoanStore
from prompts import BANK_AGENT_INSTRUCTIONS


DOCUMENTS = [
    {
        "title": "存款保险条例",
        "source_url": "https://example.com/law",
        "content": "最高偿付限额为人民币50万元。",
        "score": 0.79
    },
    {
        "title": "存款保险条例",
        "source_url": "https://example.com/law",
        "content": "存款保险实行限额偿付。",
        "score": 0.66
    }
]

SOURCES = [
    {
        "title": "存款保险条例",
        "source_url": "https://example.com/law"
    }
]


class FakeRetriever:

    def __init__(self, documents):
        self.documents = documents
        self.calls = []

    def search(self, question, top_k=3):
        self.calls.append(question)
        return self.documents[:top_k]


class FakeClient:

    def __init__(self, calls):
        self.calls = calls
        self.continue_count = 0
        self.tool_outputs = []

    def ask_with_tools(
        self, question, tools, instructions=None
    ):
        assert instructions == BANK_AGENT_INSTRUCTIONS

        assert {tool["name"] for tool in tools} == {
            "check_materials",
            "query_loan_status",
            "search_financial_knowledge"
        }

        return SimpleNamespace(
            output=self.calls,
            output_text="请提供贷款申请编号。"
        )

    def continue_after_tools(
        self,
        question,
        first_response,
        tool_outputs,
        instructions=None
    ):
        assert instructions == BANK_AGENT_INSTRUCTIONS

        self.continue_count += 1
        self.tool_outputs = tool_outputs

        return "模拟模型回答"


def make_call(name, arguments, call_id="call_001"):
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(
            arguments, ensure_ascii=False
        ),
        call_id=call_id
    )


@pytest.fixture
def make_client(tmp_path):
    store = SQLiteLoanStore(
        str(tmp_path / "test.db")
    )

    store.init_db()
    store.seed_demo_data()

    def factory(calls, documents=None):
        fake_llm = FakeClient(calls)
        fake_retriever = FakeRetriever(
            documents if documents is not None else []
        )

        app = FastAPI()
        app.include_router(bank_router)

        app.dependency_overrides[get_llm_client] = (
            lambda: fake_llm
        )

        app.dependency_overrides[get_loan_store] = (
            lambda: store
        )

        app.dependency_overrides[get_rag_retriever] = (
            lambda: fake_retriever
        )

        return TestClient(app), fake_llm, fake_retriever

    return factory


# 1. 知识检索成功、来源去重
def test_knowledge_success(make_client):
    calls = [
        make_call(
            "search_financial_knowledge",
            {"question": "存款保险最高偿付限额是多少？"}
        )
    ]

    client, llm, retriever = make_client(
        calls, DOCUMENTS
    )

    response = client.post(
        "/bank/agent",
        json={"question": "存款保险最高偿付限额是多少？"}
    )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "模拟模型回答",
        "sources": SOURCES
    }

    assert llm.continue_count == 1
    assert len(retriever.calls) == 1

    result = json.loads(llm.tool_outputs[0]["output"])

    assert result["found"] is True
    assert len(result["documents"]) == 2


# 2. 知识检索为空，后端主动拒答
def test_knowledge_empty(make_client):
    calls = [
        make_call(
            "search_financial_knowledge",
            {"question": "住房贷款利率是多少？"}
        )
    ]

    client, llm, _ = make_client(calls, [])

    response = client.post(
        "/bank/agent",
        json={"question": "住房贷款利率是多少？"}
    )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "无法根据当前知识库回答该问题。",
        "sources": []
    }

    assert llm.continue_count == 0


# 3. 贷款查询成功
def test_loan_success(make_client):
    calls = [
        make_call(
            "query_loan_status",
            {"application_id": "LN1001"}
        )
    ]

    client, llm, retriever = make_client(calls)

    response = client.post(
        "/bank/agent",
        json={"question": "查询LN1001"}
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []

    result = json.loads(llm.tool_outputs[0]["output"])

    assert result["found"] is True
    assert result["status"] == "审核中"
    assert llm.continue_count == 1
    assert retriever.calls == []


# 4. 贷款不存在，后端直接返回
def test_loan_not_found(make_client):
    calls = [
        make_call(
            "query_loan_status",
            {"application_id": "LN8888"}
        )
    ]

    client, llm, _ = make_client(calls)

    response = client.post(
        "/bank/agent",
        json={"question": "查询LN8888"}
    )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "未查询到该贷款申请记录。",
        "sources": []
    }

    assert llm.continue_count == 0


# 5. 材料检查功能回归测试
def test_check_materials(make_client):
    calls = [
        make_call(
            "check_materials",
            {
                "business_type": "个人贷款申请",
                "provided_materials": [
                    "身份证", "收入证明"
                ]
            }
        )
    ]

    client, llm, _ = make_client(calls)

    response = client.post(
        "/bank/agent",
        json={"question": "贷款材料是否齐全？"}
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []

    result = json.loads(llm.tool_outputs[0]["output"])

    assert result["is_complete"] is False
    assert result["missing_materials"] == ["征信授权书"]


# 6. 不调用工具，统一响应格式
def test_no_tool_call(make_client):
    client, llm, _ = make_client([])

    response = client.post(
        "/bank/agent",
        json={"question": "帮我查一下贷款进度"}
    )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "请提供贷款申请编号。",
        "sources": []
    }

    assert llm.continue_count == 0


# 7. 多工具调用
@pytest.mark.parametrize(
    "documents, expected_sources",
    [
        (DOCUMENTS, SOURCES),
        ([], [])
    ]
)
def test_multiple_tools(
    make_client, documents, expected_sources
):
    calls = [
        make_call(
            "query_loan_status",
            {"application_id": "LN1001"},
            "call_001"
        ),
        make_call(
            "search_financial_knowledge",
            {"question": "存款保险限额是多少？"},
            "call_002"
        )
    ]

    client, llm, _ = make_client(calls, documents)

    response = client.post(
        "/bank/agent",
        json={
            "question": "查询LN1001，同时查询存款保险限额"
        }
    )

    assert response.status_code == 200
    assert response.json()["sources"] == expected_sources

    assert llm.continue_count == 1
    assert len(llm.tool_outputs) == 2

    assert llm.tool_outputs[0]["call_id"] == "call_001"
    assert llm.tool_outputs[1]["call_id"] == "call_002"
