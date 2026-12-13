
from src.config import CHUNK_SIZE, CHUNK_OVERLAP


SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    " ",
    ""
]


def find_split_position(text, start, end):
    """
    Looks for a preferred split point within the chunk window.
    """
    min_position = start + int((end - start) * 0.7)

    for separator in SEPARATORS:
        if separator == "":
            continue

        position = text.rfind(
            separator,
            min_position,
            end
        )

        if position != -1:
            return position + len(separator)

    return end


def chunk_text(text):
    """
    Splits a text in chunks with overlap.
    """
    chunks = []
    text = text.strip()

    if not text:
        return chunks

    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(
            start + CHUNK_SIZE,
            text_length
        )

        if end < text_length:
            end = find_split_position(
                text,
                start,
                end
            )

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = end - CHUNK_OVERLAP
        # Avoid starting over from the same point every time
        start = max(next_start, start + 1)

    return chunks


def chunk_documents(documents):
    """
    Splits the documents while preserving metadata.
    """
    all_chunks = []

    for document in documents:
        text_chunks = chunk_text(
            document["text"]
        )

        for index, chunk in enumerate(text_chunks):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    **document["metadata"],
                    "chunk_index": index
                }
            })

    return all_chunks
