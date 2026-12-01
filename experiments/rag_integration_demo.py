from pathlib import Path

from sentence_transformers import SentenceTransformer

from config import Settings
from llm_client import LlmClient
from rag.embedding_retriever import FinancialRetriever
from rag.knowledge_base import build_document_chunks
from rag.rag_service import answer_with_knowledge


def main() -> None:
    client = LlmClient(api_key=Settings().api_key)
    knowledge_dir = Path(__file__).resolve().parents[1] / "rag" / "knowledge"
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
    retriever = FinancialRetriever(model, credit_documents + deposit_documents)
    result = answer_with_knowledge(
        "存款保险最高偿付限额是多少？",
        client,
        retriever.search,
    )
    print(result)


if __name__ == "__main__":
    main()
