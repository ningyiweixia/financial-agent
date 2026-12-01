
from fastapi import APIRouter, Depends, HTTPException
from dependencies import get_llm_client,get_rag_retriever
from schemas import KnowledgeRequest
from rag.rag_service import answer_with_knowledge


knowledge_router = APIRouter()

@knowledge_router.post("/bank/knowledge")
def answer_with_knowledge_router(
    data: KnowledgeRequest,
    llm_client = Depends(get_llm_client),
    retriever = Depends(get_rag_retriever),
):
    try:
        result = answer_with_knowledge(data.question, llm_client, retriever.search)
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail='大模型服务调用失败')
