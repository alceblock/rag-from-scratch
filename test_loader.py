from src.document_loader import load_pdf
from src.config import DOCUMENTS_DIR

pdf_path = DOCUMENTS_DIR / "company_handbook.pdf"

documents = load_pdf(pdf_path)

print(f"Extracted pages: {len(documents)}")

for document in documents[:2]:

    print("\n--- METADATA ---")
    print(document["metadata"])

    print("\n--- TEXT ---")
    print(document["text"][:500])