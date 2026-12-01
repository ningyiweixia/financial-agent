from sentence_transformers import SentenceTransformer

from .vector_retriever import search_documents


class FinancialRetriever:

    def __init__(
        self,
        model: SentenceTransformer,
        documents: list[dict],
        min_score: float = 0.53
    ):
        self.model = model
        self.documents = documents
        if not -1 <= min_score <= 1:
            raise ValueError("min_score must be between -1 and 1")
        self.min_score = min_score

        if not self.documents:
            self.chunk_vectors = []
            return

        # 提取所有 document["content"]
        contents=[]
        for document in documents:
            contents.append(document["content"])

        # 批量生成 Embedding
        # 保存到 self.chunk_vectors
        embeddings = self.model.encode(contents)
        self.chunk_vectors = embeddings


    def search(
        self,
        question: str,
        top_k: int = 3
    ) -> list[dict]:

        if not self.documents:
            return []
        # 为问题添加 BGE 查询指令
        query="为这个句子生成表示以用于检索相关文章："+question

        # 使用 self.model.encode() 生成问题向量
        query_vector = self.model.encode(query)

        # 调用 search_documents()
        # 返回带来源信息的 Top-K 文档
        top_k_documents = search_documents(query_vector,self.documents,self.chunk_vectors,top_k)
        return [
            document
            for document in top_k_documents
            if document["score"] >= self.min_score
        ]
