from src.retriever import retrieve

question = "What are the security procedures?"

results = retrieve(question)

for index, result in enumerate(results):

    print(f"\n--- RESULT {index + 1} ---")

    print("Source:", result["metadata"]["source"])
    print("Page:", result["metadata"]["page"])

    print("Distance:", result["distance"])
    print("Similarity:", result["similarity"])

    print("\nText:")
    print(result["text"])