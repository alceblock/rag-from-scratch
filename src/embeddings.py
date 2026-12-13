from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL

_model = None

def get_embedding_model():
    """
    Load the model only once.
    """
    global _model

    if _model is None:
        _model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu"
        )

    return _model

def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Converts a chunk list into vectors.
    """
    if not texts:
        return []

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings.tolist()

def embed_query(query: str) -> list[float]:
    """
    Converts user's question into a vector.
    """
    model = get_embedding_model()

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding.tolist()