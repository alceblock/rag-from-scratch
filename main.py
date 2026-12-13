from src.rag_pipeline import answer_question


def main():

    print("=" * 60)
    print("RAG SYSTEM - Qwen2.5-0.5B-Instruct") # check llm used and replace
    print("Write 'exit' to quit.")
    print("=" * 60)

    while True:

        question = input("\nQuestion: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Closing RAG.")
            break

        if not question:
            continue

        print("\nSearch in documents...\n")

        result = answer_question(question)

        print("=" * 60)
        print("ANSWER")
        print("=" * 60)

        print(result["answer"])

        print("\n" + "=" * 60)
        print("RETRIEVED SOURCES")
        print("=" * 60)

        for source in result["sources"]:

            print(
                f"- {source['source']} "
                f"(PAGE {source['page']})"
            )


if __name__ == "__main__":
    main()