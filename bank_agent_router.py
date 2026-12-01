import sqlite3

from fastapi import APIRouter, Depends, HTTPException

from bank_agent_service import run_bank_agent
from schemas import BankAgentRequest
from llm_client import LlmClient
from dependencies import get_llm_client,get_loan_store,get_rag_retriever
from pydantic import ValidationError
from sqlite_loan_store import SQLiteLoanStore
from rag.embedding_retriever import FinancialRetriever

bank_router = APIRouter()

@bank_router.post("/bank/agent")
def bank_agent(
    data: BankAgentRequest,
    llm_client: LlmClient = Depends(get_llm_client),
    store:SQLiteLoanStore = Depends(get_loan_store),
    retriever:FinancialRetriever=Depends(get_rag_retriever),
):
    try:
        answer=run_bank_agent(data.question, llm_client,store,retriever)
        return answer

    except RuntimeError as e:
        raise HTTPException(status_code=502, detail="大模型服务调用失败")
    except (ValueError, ValidationError) as e:
        raise HTTPException(status_code=502, detail="Agent工具调用处理失败")
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail="业务数据库查询失败")
