
def load_text_file(path: str) -> str:
    # 读取 UTF-8 文本文件
    with open(path, "r",encoding="utf-8") as f:
        return f.read()


def clean_text(text: str) -> str:
    # 清理多余空格和重复空行
    # 保留法规条款编号及必要标点
    lines=text.splitlines()
    cleaned_lines=[]
    for line in lines:
        line=line.strip()
        if line=="":
            continue
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)



def split_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 40
) -> list[str]:
    # 将文本按字符长度切分
    # 相邻文本块保留 overlap 个字符
    start = 0
    end = min(chunk_size, len(text))
    chunks = []
    if not (chunk_size > overlap and overlap >= 0):
        raise ValueError("Overlap must be less than chunk_size")
    while start < len(text):
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += chunk_size - overlap
        end += chunk_size - overlap
        end = min(end, len(text))
    return chunks

# 组装的text到chunks的函数
def document_load_split_text(
    path: str,
    chunk_size: int = 200,
    overlap: int = 40):
    text=load_text_file(path)
    cleaned_text = clean_text(text)
    chunks = split_text(cleaned_text, chunk_size, overlap)
    return chunks

if __name__ == "__main__":
    assert split_text("ABCDEFGHIJ", 6, 2) == [
        "ABCDEF", "EFGHIJ"
    ]

    assert split_text("ABCDE", 6, 2) == ["ABCDE"]

    assert split_text("", 6, 2) == []

    assert split_text("ABCDEFGHIJ", 6, 0) == [
        "ABCDEF", "GHIJ"
    ]
