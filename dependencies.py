"""
该文件负责提供依赖对象
monkeypath.setenv() 修改环境属性
"""
from fastapi import Request

from config import Settings
from sqlite_message_store import SQLiteMessageStore
from llm_client import LlmClient
from sqlite_loan_store import SQLiteLoanStore

def get_session_store(request:Request) -> SQLiteMessageStore:
    return request.app.state.store

# 自动创建一个请求对象，获取请求对象request，所以request不是一个对象，但是store都是同一个对象
def get_llm_client(request:Request) -> LlmClient:
    return LlmClient(api_key=request.app.state.settings.api_key)

def get_rag_retriever(request:Request) :
    return request.app.state.retriever

def get_loan_store(request:Request) -> SQLiteLoanStore:
    return request.app.state.loan_store
