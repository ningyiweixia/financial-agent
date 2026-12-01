from pathlib import Path

from rag.document_loader import document_load_split_text
from .retriever import search_chunks

knowledge_dir = Path(__file__).resolve().parents[1] / "rag" / "knowledge"
credit_regulation_chunks = document_load_split_text(str(knowledge_dir / "credit_regulation.txt"))
deposit_insurance_chunks = document_load_split_text(str(knowledge_dir / "deposit_insurance.txt"))
chunks=credit_regulation_chunks+deposit_insurance_chunks

questions = [
    "存款保险最高偿付限额是多少？",
    "个人不良信息保存期限是多久？",
    "银行借记卡怎么办理挂失？"
]
for question in questions:
    results = search_chunks(question, chunks, top_k=3)

    print(f"\n问题：{question}")
    print(f"检索到 {len(results)} 个 Chunk")

    for i, chunk in enumerate(results, start=1):
        print(f"\nChunk {i}:")
        print(chunk)
