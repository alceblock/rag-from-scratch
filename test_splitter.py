
from src.document_loader import load_pdf
from src.text_splitter import chunk_documents
from src.config import DOCUMENTS_DIR


# 1. Load PDF
pdf_path = DOCUMENTS_DIR / "company_handbook.pdf"

documents = load_pdf(pdf_path)


# 2. Split documents
chunks = chunk_documents(documents)


# 3. Print results
print(f"Original pages: {len(documents)}")
print(f"Generated chunks: {len(chunks)}")


# 4. Inspect first chunks
for chunk in chunks[:5]:

    print("\n" + "=" * 60)

    print("METADATA:")
    print(chunk["metadata"])

    print("\nTEXT:")
    print(chunk["text"])

    print(f"\nCharacters: {len(chunk['text'])}")
