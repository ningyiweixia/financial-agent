import json

from pydantic import BaseModel, ConfigDict,Field
from bank_tools import CHECK_MATERIALS_TOOL,check_materials,query_loan_status,QUERY_LOAN_STATUS_TOOL,search_financial_knowledge,SEARCH_FINANCIAL_KNOWLEDGE_TOOL
from rag.rag_service import extract_sources
from sqlite_loan_store import SQLiteLoanStore
from rag.embedding_retriever import FinancialRetriever
from prompts import BANK_AGENT_INSTRUCTIONS
from llm_client import LlmClient


class CheckMaterialsArgs(BaseModel):
    business_type: str
    provided_materials: list[str]

    model_config = ConfigDict(extra="forbid")   # 当输入包含未定义字段时，Pydantic 会拒绝该数据

class QueryLoanStatusArgs(BaseModel):
    # 自行完成
    application_id: str=Field(min_length=1)
    model_config = ConfigDict(extra="forbid")

class SearchFinancialKnowledgeArgs(BaseModel):
    question: str = Field(min_length=1)
    model_config = ConfigDict(extra="forbid")

# 解析返回要调用的工具
def extract_tool_calls(response) -> list[dict]:
    tool_calls = []
    for item in response.output:
        if item.type == "function_call":
            arguments = json.loads(item.arguments)
            tool_call={'name':item.name, "arguments":arguments,"call_id":item.call_id}
            tool_calls.append(tool_call)
    return tool_calls

# 执行工具
def execute_tool_call(tool_call: dict,store:SQLiteLoanStore,retriever:FinancialRetriever) -> dict:
    if tool_call["name"] == "check_materials":
        args=CheckMaterialsArgs.model_validate(tool_call["arguments"])
        result = check_materials(
            business_type=args.business_type,
            provided_materials=args.provided_materials
        )
        return result
    elif tool_call["name"] == "query_loan_status":
        args=QueryLoanStatusArgs.model_validate(tool_call["arguments"])
        result = query_loan_status(
            application_id=args.application_id,
            store=store
        )
        return result
    elif tool_call["name"] == "search_financial_knowledge":
        args=SearchFinancialKnowledgeArgs.model_validate(tool_call["arguments"])
        result = search_financial_knowledge(
            args.question,
            retriever=retriever,
        )
        return result
    else:
        raise ValueError("未知工具")

# 构建工具输出结果
def build_tool_outputs(tool_calls: list[dict],store:SQLiteLoanStore,retriever:FinancialRetriever) ->tuple[list[dict],list[dict]]:
    tool_outputs = []
    tool_results = []
    for tool_call in tool_calls:
        result = execute_tool_call(tool_call, store, retriever)
        tool_output={"type": "function_call_output","call_id": tool_call["call_id"],'output':json.dumps(result,ensure_ascii=False)}
        tool_result={
            "name": tool_call["name"],
            "result": result,
        }
        tool_outputs.append(tool_output)
        tool_results.append(tool_result)
    return tool_outputs,tool_results

def run_bank_agent(question: str, client:LlmClient,store:SQLiteLoanStore,retriever:FinancialRetriever) -> dict:
    response1=client.ask_with_tools(question,[CHECK_MATERIALS_TOOL,QUERY_LOAN_STATUS_TOOL,SEARCH_FINANCIAL_KNOWLEDGE_TOOL],BANK_AGENT_INSTRUCTIONS)
    tool_calls=extract_tool_calls(response1)
    if tool_calls:
        tool_outputs,tool_results=build_tool_outputs(tool_calls,store,retriever)
        if len(tool_outputs)==1 and tool_results[0]['name']=="search_financial_knowledge" and tool_results[0]['result']['found']==False:
            return {
                "answer": "无法根据当前知识库回答该问题。",
                "sources": []
            }
        if len(tool_outputs)==1 and tool_results[0]['name']=="query_loan_status" and tool_results[0]['result']['found']==False:
            return {
                "answer": "未查询到该贷款申请记录。",
                "sources": []
            }
        output=client.continue_after_tools(question,response1,tool_outputs,BANK_AGENT_INSTRUCTIONS)
        sources=collect_agent_sources(tool_results)
        return {
            "answer": output,
            "sources": sources
        }
    else:
        return {
            "answer":response1.output_text,
            "sources": []
        }

def collect_agent_sources(
    tool_results: list[dict]
) -> list[dict]:
    documents=[]
    for tool_result in tool_results:
        if tool_result['name'] == "search_financial_knowledge":
            documents.extend(tool_result['result']['documents'])
    sources=extract_sources(documents)
    return sources
