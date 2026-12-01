from sentence_transformers import SentenceTransformer

from rag.document_loader import document_load_split_text
from rag.vector_retriever import vector_search

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

# 1. 加载两份金融法规，并合并 chunks
chunks1=document_load_split_text('rag/knowledge/credit_regulation.txt')
chunks2=document_load_split_text('rag/knowledge/deposit_insurance.txt')
chunks=chunks1 + chunks2

# 2. 批量生成所有 chunk 的 Embedding
# 提示：model.encode(chunks)
embedding_chunks = model.encode(chunks)
questions = [
    "存款保险最高偿付限额是多少？",
    "个人不良信息保存期限是多久？",
    "银行借记卡怎么办理挂失？"
]
query_questions = ["为这个句子生成表示以用于检索相关文章："+question for question in questions]
embedding_questions = model.encode(query_questions)
# 4. 为每个问题生成 Embedding
for embedding_question,question in zip(embedding_questions,questions):
    print(f'问题：{question}')
    print(vector_search(embedding_question,chunks,embedding_chunks))
