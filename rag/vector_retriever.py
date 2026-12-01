import math
import numpy as np


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError('vector_a and vector_b must have the same length')
    ab_dot=0
    for a, b in zip(vector_a, vector_b):
        ab_dot += a*b

    a_norm = 0
    for a in vector_a:
        a_norm += a*a
    a_norm = math.sqrt(a_norm)
    if a_norm == 0:
        raise ValueError('a_norm is 0')
    b_norm = 0
    for b in vector_b:
        b_norm += b*b
    b_norm = math.sqrt(b_norm)
    if b_norm == 0:
        raise ValueError('b_norm is 0')

    cosine = ab_dot/(a_norm*b_norm)
    return cosine

def vector_search(
    query_vector: list[float],
    chunks: list[str],
    chunk_vectors: list[list[float]],
    top_k: int = 3
) -> list[tuple[str, float]]:
    if top_k <= 0:
        raise ValueError('top_k must be greater than 0')
    if len(chunk_vectors) != len(chunks):
        raise ValueError('chunks and chunk_vectors must have the same length')
    cosine_similarity_list = []
    for chunk_vector,chunk in zip(chunk_vectors, chunks):
        cosine = cosine_similarity(chunk_vector, query_vector)
        cosine_similarity_list.append((chunk, cosine))
    cosine_similarity_list.sort(key=lambda x: x[1], reverse=True)
    return cosine_similarity_list[:top_k]

def search_documents(
    query_vector: list[float],
    documents: list[dict],
    chunk_vectors: list[list[float]],
    top_k: int = 3
) -> list[dict]:
    if top_k <= 0:
        raise ValueError('top_k must be greater than 0')
    if documents is None or len(documents) == 0:
        return []
    if len(chunk_vectors) != len(documents):
        raise ValueError('chunk_vectors and documents must have the same length')
    cosine_similarity_list = []
    for chunk_vector, document in zip(chunk_vectors, documents):
        cosine = cosine_similarity(chunk_vector, query_vector)
        result=document.copy()
        result['score'] = float(cosine)
        cosine_similarity_list.append(result)
    cosine_similarity_list.sort(key=lambda x: x['score'], reverse=True)
    return cosine_similarity_list[:top_k]






if '__main__' == __name__:
    import math

    documents = [
        {"content": "文本A", "title": "法规A", "source_url": "url_A"},
        {"content": "文本B", "title": "法规B", "source_url": "url_B"},
        {"content": "文本C", "title": "法规C", "source_url": "url_C"}
    ]

    results = search_documents(
        query_vector=[1, 0],
        documents=documents,
        chunk_vectors=[[1, 0], [0, 1], [1, 1]],
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["title"] == "法规A"
    assert results[0]["score"] == 1.0

    assert results[1]["title"] == "法规C"
    assert math.isclose(results[1]["score"], 0.70710678, rel_tol=1e-6)

    # 原始字典不能被修改
    assert "score" not in documents[0]
