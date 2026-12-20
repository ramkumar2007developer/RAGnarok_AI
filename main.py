from src.query import ask_question

if __name__ == "__main__":
    while True:
        question = input("\nEnter your question (or type 'exit' to quit): ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        answer = ask_question(question)
        print("Answer:\n")
        print(answer)
        print("-" * 50)
