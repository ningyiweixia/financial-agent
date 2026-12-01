from sentence_transformers import SentenceTransformer
from rag.vector_retriever import cosine_similarity

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

question = "银行存款最多可以获得多少保险保障？"
query_text = "为这个句子生成表示以用于检索相关文章：" + question

chunk1 = "存款保险实行限额偿付，最高偿付限额为人民币50万元。"

chunk2 = "征信机构对个人不良信息的保存期限为5年。"

chunks = [chunk1, chunk2]
embedding_chunks = model.encode(chunks)
print(embedding_chunks.shape)
embedding_question = model.encode(query_text)

# tolist 将Numpy数组转成list
for chunk in embedding_chunks:
    cosine = cosine_similarity(embedding_question, chunk)
    print(cosine)
