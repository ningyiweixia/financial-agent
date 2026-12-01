from fastapi import APIRouter, Depends, HTTPException,Query
from schemas import ChatRequest, MultiChatRequest
from dependencies import get_llm_client, get_session_store
from llm_client import LlmClient
from sqlite_message_store import SQLiteMessageStore
from llm_service import chat_multi


router = APIRouter()


@router.post("/chat")
def chat(
    data: ChatRequest,
    llm_client: LlmClient = Depends(get_llm_client)
):
    try:
        answer = llm_client.ask(
            question=data.question,
            role=data.role
        )
        return {"answer": answer}

    except RuntimeError as e:
        raise HTTPException(
            status_code=502,
            detail="大模型服务调用失败"
        ) from e


@router.post("/chat/multi")
def multi_chat(
    data: MultiChatRequest,
    llm_client: LlmClient = Depends(get_llm_client),
    store: SQLiteMessageStore = Depends(get_session_store)
):
    try:
        answer = chat_multi(
            session_id=data.session_id,
            question=data.question,
            role=data.role,
            client=llm_client,
            store=store
        )

        return {
            "session_id": data.session_id,
            "answer": answer
        }

    except RuntimeError as e:
        raise HTTPException(
            status_code=502,
            detail="大模型服务调用失败"
        ) from e


@router.delete("/sessions/{session_id}")
def delete_session(
        session_id: str,
        store: SQLiteMessageStore = Depends(get_session_store)
):
    result=store.delete_session(session_id)
    if result:
        return {"message": '删除成功'}
    else:
        raise HTTPException(
            status_code=404,
            detail='会话不存在'
        )

@router.get("/sessions/{session_id}/messages")
def get_session_messages(
        session_id: str,
        store: SQLiteMessageStore = Depends(get_session_store),
        limit: int = Query(default=10, ge=1, le=100),
        offset: int = Query(default=0, ge=0)
):
    messages=store.get_messages(session_id,limit,offset)
    return messages
