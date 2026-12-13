from src.config import DOCUMENTS_DIR
from src.document_loader import load_pdf
from src.text_splitter import chunk_documents

from src.embeddings import embed_documents
from src.vector_store import (
    reset_collection,
    add_chunks
)


def ingest_documents():

    # 1. Identifies the PDFs
    pdf_files = sorted(
        DOCUMENTS_DIR.glob("*.pdf")
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF found in {DOCUMENTS_DIR}"
        )

    print(f"PDF found: {len(pdf_files)}")

    # 2. Text extraction
    documents = []

    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path.name}")

        documents.extend(
            load_pdf(pdf_path)
        )

    print(f"Extracted pages: {len(documents)}")

    # 3. Chunking
    chunks = chunk_documents(documents)

    print(f"Generated chunks: {len(chunks)}")

    if not chunks:
        raise ValueError(
            "No chunk has been generated from documents."
        )

    # 4. Embeddings
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embed_documents(texts)

    # 5. Saving in ChromaDB
    '''
    Note: in this initial version reset_collection() clears existing records and rebuilds the index.
    This is intentonal to avoid leaving stale chunks in the database when a PDF is updated.
    MEMO: Plan to implement incremental updates later.
    '''
    reset_collection()

    add_chunks(
        chunks,
        embeddings
    )

    print("\nIndexing completed!")


if __name__ == "__main__":
    ingest_documents()