import pymupdf

from pathlib import Path


def load_pdf(file_path: Path) -> list[dict]:
    documents = []
    pdf = pymupdf.open(file_path)

    for page_number, page in enumerate(pdf):
        text = page.get_text("text")

        if not text.strip():
            continue

        documents.append({
            "text": text,
            "metadata": {
                "source": file_path.name,
                "page": page_number + 1
            }
        })

    pdf.close()

    return documents