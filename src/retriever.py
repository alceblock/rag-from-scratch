from src.config import TOP_K

from src.embeddings import embed_query
from src.vector_store import search_similar


def retrieve(query: str, top_k: int = TOP_K):
    """
    Retrieves the most relevant chunks to the query.
    """
    # 1. Trasforms the query in embedding
    query_embedding = embed_query(query)

    # 2. Search the chunk in ChromaDB
    results = search_similar(
        query_embedding=query_embedding,
        top_k=top_k
    )

    return results