
def get_bigrams(text: str) -> set[str]:
    bigrams = set()
    for i in range(len(text) - 1):
        bigrams.add(text[i:i + 2])
    return bigrams

def calculate_score(question: str, chunk: str) -> int:
    question_bigrams = get_bigrams(question)
    chunk_bigrams = get_bigrams(chunk)
    common = question_bigrams & chunk_bigrams
    return len(common)

def search_chunks(
    question: str,
    chunks: list[str],
    top_k: int = 3
) -> list[str]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    scores = []
    for chunk in chunks:
        score = calculate_score(question, chunk)
        if score > 0:
            scores.append([score, chunk])
    scores.sort(reverse=True, key=lambda x: x[0])
    scores_chunks = scores[:top_k]
    return [item[1] for item in scores_chunks]

if '__main__' == __name__:
    assert search_chunks(
        "存款保险",
        ["存款保险条例", "个人征信报告"],
        top_k=2
    ) == ["存款保险条例"]

    assert search_chunks(
        "存款保险",
        ["个人征信报告"],
        top_k=3
    ) == []
