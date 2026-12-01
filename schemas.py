"""
该文件负责提供校验模型
"""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str=Field(min_length=1)
    role: str="Python老师"

class MultiChatRequest(BaseModel):
    session_id: str=Field(min_length=1)
    question: str=Field(min_length=1)
    role: str="Python老师"

class BankAgentRequest(BaseModel):
    question: str=Field(min_length=1)

class KnowledgeRequest(BaseModel):
    question: str=Field(min_length=1)
