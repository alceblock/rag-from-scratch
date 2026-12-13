import hashlib
import chromadb

from src.config import CHROMA_DIR

COLLECTION_NAME = "rag_documents"

def get_client():
    """
    Creates a persistent ChromaDB client.
    """
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

def get_collection():
    """
    Retrieves or creates the collection.
    """
    client = get_client()

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )
    return collection

def reset_collection():
    """
    Deletes previous records.
    Useful when rebuilding the index..
    """
    collection = get_collection()

    existing_ids = collection.get()["ids"]

    if existing_ids:
        collection.delete(ids=existing_ids)

    return collection


def generate_id(chunk):
    """
    Generates a deterministic ID for each chunk.
    """
    metadata = chunk["metadata"]

    raw_id = (
        f"{metadata['source']}_"
        f"{metadata['page']}_"
        f"{metadata['chunk_index']}_"
        f"{chunk['text']}"
    )

    return hashlib.sha256(
        raw_id.encode("utf-8")
    ).hexdigest()


def add_chunks(chunks, embeddings):
    """
    Saves chunk, embeddings and metadata.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks and embeddings does not match."
        )

    if not chunks:
        return

    collection = get_collection()

    ids = [
        generate_id(chunk)
        for chunk in chunks
    ]

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    print(f"Saved {len(chunks)} chunks in ChromaDB.")


def search_similar(query_embedding, top_k=3):
    """
    Retrieves the chunks most similar to the query.
    """
    collection = get_collection()

    total_documents = collection.count()

    if total_documents == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_documents),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_chunks.append({
            "text": document,
            "metadata": metadata,
            "distance": distance,
            "similarity": 1 - distance
        })

    return retrieved_chunks