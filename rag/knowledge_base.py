from .document_loader import document_load_split_text

def build_document_chunks(
    path: str,
    title: str,
    source_url: str
) -> list[dict]:
    chunks = document_load_split_text(path)
    chunks_list=[]
    for chunk in chunks:
        chunks_list.append({'content':chunk,'title':title,'source_url':source_url})
    return chunks_list
