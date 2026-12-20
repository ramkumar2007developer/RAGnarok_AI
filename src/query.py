import chromadb
from langchain_groq import ChatGroq
from src.config import CHROMA_PATH, COLLECTION_NAME, GENERATION_MODEL
from src.embeddings import get_embeddings

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
llm = ChatGroq(model=GENERATION_MODEL, temperature=0)

DOCUMENT_OVERVIEW_PHRASES = (
    "summarize",
    "summary",
    "overview",
    "main topics",
    "key topics",
    "key takeaways",
    "what is this pdf about",
    "what is this document about",
    "what does this pdf cover",
    "what does this document cover",
    "How many types of RAG are there",
    "Give Types of RAG System"
    "Give Related Information about RAG System"
)


def get_document_context(question: str) -> str:
    if collection.count() == 0:
        return ""

    is_document_overview = any(
        phrase in question.casefold() for phrase in DOCUMENT_OVERVIEW_PHRASES
    )

    if is_document_overview:
        results = collection.get(include=["documents"])
        chunks = sorted(
            zip(results["ids"], results["documents"]),
            key=lambda item: int(item[0].rsplit("-", 1)[-1]),
        )
        retrieved_chunks = [chunk_text for _, chunk_text in chunks]
    else:
        question_embedding = get_embeddings([question])[0]
        results = collection.query(query_embeddings=[question_embedding], n_results=5)
        retrieved_chunks = results["documents"][0] or []

    return "\n\n--- Retrieved Chunk ---\n\n".join(retrieved_chunks)


def ask_question(question: str):
    is_document_overview = any(
        phrase in question.casefold() for phrase in DOCUMENT_OVERVIEW_PHRASES
    )

    if is_document_overview:
        results = collection.get(include=["documents"])
        chunks = sorted(
            zip(results["ids"], results["documents"]),
            key=lambda item: int(item[0].rsplit("-", 1)[-1]),
        )
        retrieved_ids = [chunk_id for chunk_id, _ in chunks]
        retrieved_chunks = [chunk_text for _, chunk_text in chunks]
        distances = None
    else:
        # Step 8: User Query -> Query Embedding
        question_embedding = get_embeddings([question])[0]

        # Step 9: Retriever -> Search the Vector Database
        results = collection.query(query_embeddings=[question_embedding], n_results=5)
        retrieved_ids = results["ids"][0]
        retrieved_chunks = results["documents"][0] or []
        distances = results["distances"][0]

    if not retrieved_chunks:
        return "No document chunks are indexed yet. Run `python -m src.ingest` from the project folder, then ask again."

    if is_document_overview:
        print(f"\nUsing all {len(retrieved_chunks)} indexed chunks for the document overview.\n")
    else:
        print("\nRetrieved chunks:\n")
        for i, (chunk_id, chunk_text, distance) in enumerate(
            zip(retrieved_ids, retrieved_chunks, distances), start=1
        ):
            print(f"--- Result {i} | {chunk_id} | distance={distance:.4f} ---")
            print(chunk_text[:300])
            print()

    # Step 10: Build Prompt
    context = "\n\n--- Retrieved Chunk ---\n\n".join(retrieved_chunks)

    prompt = f"""Answer the user's question using only the document context below.
For a summary or overview, synthesize the full document context. If the answer is not present in the context, say that the information is not available in the provided document.
Document Context:{context}
User Question:{question}""".strip()

    # Step 11: Generate the Answer using Groq
    response = llm.invoke(prompt)
    answer = response.content
    return answer
