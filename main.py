from contextlib import asynccontextmanager
from pathlib import Path
from rag.embedding_retriever import FinancialRetriever
from rag.knowledge_base import build_document_chunks
from rag.knowledge_router import knowledge_router
from sqlite_message_store import SQLiteMessageStore
from fastapi import FastAPI,HTTPException
from chat_router import router as chat_router
from config import Settings
from bank_agent_router import bank_router
from sentence_transformers import SentenceTransformer
from sqlite_loan_store import SQLiteLoanStore

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = getattr(app.state, 'settings', None)
    if settings is None:
        settings = Settings()
        app.state.settings = settings

    store = SQLiteMessageStore(settings.db_path)
    store.init_db()
    app.state.store = store
    loan_store = SQLiteLoanStore(settings.db_path)
    loan_store.init_db()
    loan_store.seed_demo_data()
    app.state.loan_store = loan_store

    knowledge_dir = Path(__file__).resolve().parent /"rag"/ "knowledge"
    credit_documents = build_document_chunks(
        str(knowledge_dir / "credit_regulation.txt"),
        "征信业管理条例",
        "https://xzfg.moj.gov.cn/front/law/detail?LawID=362",
    )
    deposit_documents = build_document_chunks(
        str(knowledge_dir / "deposit_insurance.txt"),
        "存款保险条例",
        "https://policy.mofcom.gov.cn/claw/clawContent.shtml?id=6641",
    )

    model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    app.state.retriever = FinancialRetriever(model,credit_documents+deposit_documents)
    yield

def create_app(settings:Settings|None=None) -> FastAPI:
    app = FastAPI(lifespan=lifespan)
    app.include_router(chat_router)
    app.include_router(bank_router)
    app.include_router(knowledge_router)
    if settings is not None:
        app.state.settings = settings
    return app

app = create_app()
