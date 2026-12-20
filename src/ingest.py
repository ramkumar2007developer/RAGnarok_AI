from pypdf import PdfReader
import chromadb
from src.config import PDF_PATH, CHROMA_PATH, COLLECTION_NAME
from src.embeddings import get_embeddings

def run_ingestion():
    # Step 4: PDF Reader
    reader = PdfReader(PDF_PATH)

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        pages.append({
            "page": page_number,
            "text": page_text
        })

    text = "\n".join(page["text"] for page in pages)
    print("Pages:", len(pages))
    print("Characters extracted:", len(text))

    # Step 5: Chunking
    chunk_size = 500
    overlap = 50

    chunks = []
    start = 0
    chunk_id = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "id": f"chunk-{chunk_id}",
                "text": chunk_text
            })
            chunk_id += 1

        start += chunk_size - overlap

    print("Total chunks:", len(chunks))

    # Step 6: Generate Embeddings
    chunk_texts = [chunk["text"] for chunk in chunks]
    chunk_embeddings = get_embeddings(chunk_texts)
    print("Number of embeddings:", len(chunk_embeddings))
    print("Embedding dimensions:", len(chunk_embeddings[0]))

    # Step 7: Store in the Vector Database
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=chunk_embeddings,
        metadatas=[{"source": PDF_PATH} for _ in chunks]
    )

    print("Chunks stored in Vector Database:", collection.count())

if __name__ == "__main__":
    run_ingestion()
