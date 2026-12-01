from types import SimpleNamespace
import pytest
from bank_agent_service import run_bank_agent,execute_tool_call
import json
from pydantic import ValidationError
from config import Settings
from dependencies import get_llm_client
from main import create_app
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("stub_embedding_model")


def test_run_bank_agent_with_tool():
    class FakeClient:
        def __init__(self):
            self.output = None

        def ask_with_tools(self, question, tools, instructions=None):
            # TODO: 返回模拟的响应对象
            item = SimpleNamespace(
                type="function_call",
                name="check_materials",
                arguments='{"business_type":"借记卡开户","provided_materials":["身份证"]}',
                call_id="call_001"
            )
            response = SimpleNamespace(
                output=[]
            )
            response.output.append(item)
            return response


        def continue_after_tools(
                self, question, first_response, tool_outputs, instructions=None
        ):
            # TODO: 保存 tool_outputs，供测试断言
            self.output = tool_outputs
            # TODO: 返回模拟的最终回答
            output = 'success'
            return output

    # 1. 创建 FakeClient
    fake_client = FakeClient()
    # 2. 调用 run_bank_agent()
    output = run_bank_agent('我要办理', fake_client, store=None, retriever=None)
    # 3. 检查最终回答
    assert output == {"answer": "success", "sources": []}
    # 4. 检查工具执行结果
    tool_output = fake_client.output[0]

    assert tool_output["type"] == "function_call_output"
    assert tool_output["call_id"] == "call_001"
    result = json.loads(tool_output["output"])
    assert result["is_complete"] is False
    assert result["missing_materials"] == ["手机号"]

def test_run_bank_agent_without_tool():
    class FakeClient:
        def ask_with_tools(self, question, tools, instructions=None):
            # TODO: 返回模拟的响应对象
            response = SimpleNamespace(
                output=[],
                output_text='hello'
            )
            return response

        def continue_after_tools(
                self, question, first_response, tool_outputs, instructions=None
        ):
            raise AssertionError('不应该调用该方法')

    fake_client = FakeClient()
    output = run_bank_agent('bangli', fake_client, store=None, retriever=None)
    assert output == {"answer": "hello", "sources": []}

def test_execute_unknown_tool():
    # TODO: 构造一个未知工具
    tool_call = {
        "name": "transfer_money",
        "arguments": {},
        "call_id": "call_002"
    }
    # TODO: 使用 pytest.raises(ValueError)，预期会抛出
    pytest.raises(ValueError, execute_tool_call, tool_call, store=None, retriever=None)

def test_illegal_properties_tool():
    tool_call = {
        "name": "check_materials",
        "arguments": {
            "business_type": "借记卡开户",
            "provided_materials": 123
        },
        "call_id": "call_003"
    }
    # 数据结构校验失败
    pytest.raises(ValidationError, execute_tool_call, tool_call, store=None, retriever=None)

def test_bank_agent_llm_failure(tmp_path):
    class FakeClient:
        def ask_with_tools(self, question, tools, instructions=None):
            raise RuntimeError('模拟请求失败')
    # TODO: 创建测试 app
    app=create_app(settings=Settings(db_path=str(tmp_path/'test.db')))
    # TODO: 使用 dependency_overrides 注入 FakeClient
    app.dependency_overrides[get_llm_client] = lambda: FakeClient()
    # TODO: POST /bank/agent
    with TestClient(app) as client:
        response=client.post('/bank/agent',json={'question':"我想开户"})
        assert response.status_code == 502
        assert response.json()["detail"] == "大模型服务调用失败"

def test_bank_agent_unknown_tool_http(tmp_path):
    item = SimpleNamespace(
        type="function_call",
        name="transfer_money",
        arguments="{}",
        call_id="call_004"
    )
    class FakeClient:
        def ask_with_tools(self, question, tools, instructions=None):
            response = SimpleNamespace(
                output=[item],
            )
            return response
    app=create_app(settings=Settings(db_path=str(tmp_path/'test.db')))
    app.dependency_overrides[get_llm_client] = lambda: FakeClient()
    with TestClient(app) as client:
        response=client.post('/bank/agent',json={'question':"我想开户"})
        assert response.status_code == 502

# 1. 模型生成非法工具参数 → HTTP 502
def test_bank_agent_invalid_arguments_http(tmp_path):
    class FakeClient:
        def ask_with_tools(self, question, tools, instructions=None):
            item = SimpleNamespace(
                type="function_call",
                name="check_materials",
                arguments=json.dumps({
                    "business_type": "借记卡开户",
                    "provided_materials": 123
                }),
                call_id="call_005"
            )
            return SimpleNamespace(output=[item])

    app = create_app(
        settings=Settings(db_path=str(tmp_path / "test_invalid.db"))
    )
    app.dependency_overrides[get_llm_client] = lambda: FakeClient()

    with TestClient(app) as client:
        response = client.post(
            "/bank/agent",
            json={"question": "我想办理借记卡开户"}
        )

        assert response.status_code == 502


# 2. 不支持的银行业务类型 → HTTP 502
def test_bank_agent_unsupported_business_http(tmp_path):
    class FakeClient:
        def ask_with_tools(self, question, tools, instructions=None):
            item = SimpleNamespace(
                type="function_call",
                name="check_materials",
                arguments=json.dumps({
                    "business_type": "信用卡提额",
                    "provided_materials": ["身份证"]
                }, ensure_ascii=False),
                call_id="call_006"
            )
            return SimpleNamespace(output=[item])

    app = create_app(
        settings=Settings(db_path=str(tmp_path / "test_business.db"))
    )
    app.dependency_overrides[get_llm_client] = lambda: FakeClient()

    with TestClient(app) as client:
        response = client.post(
            "/bank/agent",
            json={"question": "我要办理信用卡提额"}
        )

        assert response.status_code == 502


# 3. 原有聊天接口回归测试 → HTTP 200
def test_chat_still_works_after_agent_added(tmp_path):
    class FakeClient:
        def ask(self, question, role="Python老师"):
            return "普通聊天接口正常"

    app = create_app(
        settings=Settings(db_path=str(tmp_path / "test_chat.db"))
    )
    app.dependency_overrides[get_llm_client] = lambda: FakeClient()

    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={
                "question": "你好",
                "role": "Python老师"
            }
        )

        assert response.status_code == 200
        assert response.json()["answer"] == "普通聊天接口正常"
