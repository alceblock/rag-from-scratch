def build_prompt(question, retrieved_chunks):
    context_parts = []

    for index, chunk in enumerate(retrieved_chunks):
        metadata = chunk["metadata"]

        context_parts.append(
            f"""[CHUNK {index + 1}]
            SOURCE: {metadata.get("source")}
            PAGE: {metadata.get("page")}
            TEXT:
            {chunk["text"]}
            """
        )

    context = "\n".join(context_parts)

    system_message = """Your sole task is to find the answer to the question within the provided text.

    RULES:
    - Use exclusively the text from the chunks.
    - Look for a sentence that directly answers the question.
    - If you find the answer, copy it from the text without modifying it.
    - Do not deduce, interpret, or invent information.
    - Do not confuse similar information that is irrelevant to the question.
    - Ignore chunks that do not contain the answer.
    - If no chunk contains the answer, return exactly:
    INFORMATION NOT PRESENT

    REQUIRED FORMAT:

    ANSWER: [sentence copied from the document]
    SOURCE: [document name]
    PAGE: [page number]

    If the information is not present, return exclusively:
    INFORMATION NOT PRESENT

    Do not add comments, explanations, or introductions.
    """

    user_message = f"""DOCUMENTS:

    {context}

    QUESTION:
    {question}

    Find and copy the answer directly from the documents."""

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]
