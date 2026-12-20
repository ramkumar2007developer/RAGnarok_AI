# RAGnarok AI

RAGnarok AI is a document-grounded question-answering app. It indexes PDF text in ChromaDB, retrieves relevant context for a question, and uses Groq to generate an answer. Use it from either the terminal or the web chat.

## Pipeline

![RAGnarok AI pipeline workflow](docs/rag-workflow.svg)

### How it works

1. Ingestion reads the configured PDF with PyPDF, splits its text into 500-character chunks with 50-character overlap, creates embeddings, and stores the chunks in the persistent ChromaDB collection.
2. For document overview questions, retrieval supplies all indexed chunks in chunk order. For specific questions, it retrieves the five closest chunks.
3. The selected context is sent to Groq with the question. The web app also includes the chat history and plain-text tutor instructions.

Both interfaces use the same PDF collection and embedding model. They use different answer-generation models:

| Component | Model |
| --- | --- |
| Embeddings, used by terminal and web retrieval | `sentence-transformers/all-MiniLM-L6-v2` |
| Terminal answer generation | `openai/gpt-oss-20b` |
| Web answer generation | `openai/gpt-oss-120b` |

## Requirements

- Python 3.10 or newer
- A Groq API key
- The project PDF, or another PDF uploaded through the web app

Create a `.env` file in the project root:

```text
GROQ_API_KEY=your_groq_api_key
```

Keep the key private. `.env`, the virtual environment, and the Chroma database are excluded from Git.

## Install

Run these commands from the project root in PowerShell. If the `venv` folder does not exist yet, create it first with `py -m venv venv`.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart
```

The second command installs the web server and multipart upload dependencies, which are not listed in the existing `requirements.txt`.

## Run from the terminal

Index the default PDF before asking questions. Re-run ingestion after changing the PDF:

```powershell
.\venv\Scripts\python.exe -m src.ingest
.\venv\Scripts\python.exe main.py
```

Type a question at the prompt. Enter `exit` or `quit` to stop.

## Run the web app

Open two PowerShell terminals in the project root.

In the first terminal, start FastAPI:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

In the second terminal, serve the frontend:

```powershell
.\venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

Open [http://localhost:5500](http://localhost:5500) in a browser. Choose a PDF and click **Upload PDF**; wait for the indexing confirmation before asking questions. The upload replaces the PDF at the configured `PDF_PATH` and rebuilds the ChromaDB collection.

## Web API

- `POST /chat` accepts JSON containing the existing `messages` history and returns `{"reply": "..."}`.
- `POST /upload` accepts a PDF as multipart form data in the `file` field, saves it to `PDF_PATH`, and runs ingestion.

## Configuration

The default PDF, ChromaDB directory, collection, embedding model, and terminal generation model are configured in `src/config.py`. The backend uses those same PDF and ChromaDB paths and applies its own tutor prompt and web generation model in `backend/main.py`.

The ChromaDB directory is local generated data and is not pushed to GitHub. Run ingestion locally after cloning, or upload a PDF through the web page.
