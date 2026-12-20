from langchain_huggingface import HuggingFaceEmbeddings
from src.config import EMBEDDING_MODEL

embedding_client = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def get_embeddings(texts, batch_size=100):
    all_embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        batch_embeddings = embedding_client.embed_documents(batch)
        all_embeddings.extend(batch_embeddings)

    return all_embeddings
