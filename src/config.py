import os
from dotenv import load_dotenv

load_dotenv()

# Loads GROQ_API_KEY from .env into os.environ just like getpass did in Colab
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")

PDF_PATH = "data/RAG_System_Concepts_Revision_Notes.pdf"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "employee_handbook"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL = "openai/gpt-oss-20b"
