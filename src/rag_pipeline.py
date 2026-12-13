from src.retriever import retrieve
from src.prompt import build_prompt
from src.llm import generate_response
from src.config import DO_DEBUG


def answer_question(question: str):

    # 1. Retrieval
    retrieved_chunks = retrieve(question)
    #------------------------------------------------------------------
    if DO_DEBUG:
        print("\n" + "=" * 60)
        print("RETRIEVED CONTEXT")
        print("=" * 60)

        for i, chunk in enumerate(retrieved_chunks, start=1):

            print(f"\n--- CHUNK {i} ---")
            print(f"Document: {chunk['metadata']['source']}")
            print(f"Page: {chunk['metadata']['page']}")
            print(f"Chunk index: {chunk['metadata']['chunk_index']}")
            print(f"Distance: {chunk['distance']:.4f}")
            print(f"Similarity: {chunk['similarity']:.4f}")
            print("\nTEXT:")
            print(chunk["text"])
    #------------------------------------------------------------------

    if not retrieved_chunks:
        return {
            "answer": (
                "I've not found any information "
                "in available documents."
            ),
            "sources": []
        }

    # 2. Prompt construction
    messages = build_prompt(
        question,
        retrieved_chunks
    )

    # 3. LLM generation
    answer = generate_response(messages)

    # 4. Retrieve used sources
    sources = []

    seen_sources = set()

    for chunk in retrieved_chunks:

        metadata = chunk["metadata"]

        source = (
            metadata.get("source"),
            metadata.get("page")
        )

        if source not in seen_sources:

            seen_sources.add(source)

            sources.append({
                "source": source[0],
                "page": source[1]
            })

    return {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": retrieved_chunks
    }