# Ask your PDF

A self-hosted chatbot that answers questions about a PDF you upload. It uses retrieval-augmented generation (RAG): the document is split into chunks, embedded, and stored in a vector database, and each question is answered by a local LLM using only the most relevant chunks.

Everything runs on your machine through Docker and [Ollama](https://ollama.com). No API keys, and your documents never leave your computer.

![Ask your PDF: a document loaded on the left and a question answered from it on the right](docs/screenshot.png)

## How it works

```mermaid
flowchart LR
    subgraph Index["Upload a PDF"]
        A[PDF] --> B[Extract text<br/>pypdf]
        B --> C[Split into chunks<br/>1024 chars, 64 overlap]
        C --> D[Embed chunks<br/>nomic-embed-text]
        D --> E[(Chroma<br/>vector store)]
    end
    subgraph Ask["Ask a question"]
        Q[Question] --> F[Embed question]
        F --> G[Retrieve 6 chunks<br/>MMR search]
        E --> G
        G --> H[llama3.2 answers<br/>from those chunks]
        H --> R[Answer]
    end
```

| Part | Tech |
|---|---|
| Web app | Flask + gunicorn, plain HTML/JS front end |
| RAG pipeline | LangChain (LCEL chain on `langchain-core` 1.x) |
| Embeddings | `nomic-embed-text` via Ollama |
| LLM | `llama3.2` via Ollama |
| Vector store | Chroma 1.x (in memory) |
| PDF parsing | pypdf |
| Runtime | Docker Compose |

## Run it

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with Compose).

```bash
docker compose up -d --build
```

Then open http://localhost:8000, add a PDF, and ask questions about it.

The first start downloads the Ollama models (about 2.3 GB) into a Docker volume, so it takes a few minutes. Later starts are fast.

Stop it with:

```bash
docker compose down
```

### Configuration

Copy `.env.example` to `.env` to change defaults:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | Chat model used to write answers |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model for chunks and questions |
| `LOG_LEVEL` | `INFO` | Python log level for the RAG pipeline |

Any model from the [Ollama library](https://ollama.com/library) works; it's pulled automatically on the next `docker compose up`.

### GPU

Generation runs on CPU by default, which takes a few seconds per answer. With an NVIDIA GPU, uncomment the `deploy` block under the `ollama` service in `compose.yaml`.

## API

| Method | Path | Body | Response |
|---|---|---|---|
| `GET` | `/` | | Chat page |
| `POST` | `/process-document` | multipart form, field `file` (PDF, max 50 MB) | `{"botResponse": "...", "filename": "..."}` |
| `POST` | `/process-message` | JSON `{"userMessage": "..."}` | `{"botResponse": "..."}` |

## Project layout

```
app.py              Flask routes
worker.py           RAG pipeline: load, split, embed, retrieve, answer
templates/          Chat page
Dockerfile          App image (Python 3.14, non-root user)
compose.yaml        App + Ollama + one-shot model download
```

## Limitations

- One document at a time. Uploading a new PDF replaces the previous one, and it's shared by everyone using the server.
- Each question is answered on its own; follow-up questions don't see earlier turns.
- Scanned PDFs (images without a text layer) can't be read.
- The vector store lives in memory, so restarting the server clears the loaded document.
