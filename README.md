# Ask your PDF

A self-hosted chatbot that answers questions about a PDF you upload. It uses retrieval-augmented generation (RAG): the document is split into chunks, embedded, and stored in a vector database, and each question is answered by a local LLM using only the most relevant chunks.

Everything runs on your machine through Docker and [Ollama](https://ollama.com). No API keys, and your documents never leave your computer.

![Ask your PDF: a document loaded on the left, and two answers on the right, the second showing the pages and quotes it came from](docs/screenshot.jpg)

- **Several documents at once.** Each upload is added to a list of tabs. Click one to switch to it, with its own conversation, and reloading the page keeps them.
- **Answers show their sources.** Each answer lists the pages it came from, with the matching passage, so you can check it.
- **Follow-up questions work.** "When does it launch?" after "Who leads Project Falcon?" is understood as being about Falcon.
- **Answers stream in** word by word instead of after a long wait.
- **No guessing.** If the document doesn't contain the answer, it says so instead of using outside knowledge.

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
        Q[Question] --> F[Search the question<br/>+ the topic, if a follow-up]
        F --> G[Top 6 chunks<br/>by similarity]
        E --> G
        G --> H[llama3.2 answers from those chunks<br/>+ the last 2 exchanges]
        G --> S[Sources: pages that<br/>clearly matched]
        H --> R[Streamed answer]
    end
```

**Follow-ups.** Small local models are unreliable at rewriting follow-up questions (they tend to answer them instead), so the app doesn't ask the model to. A question that refers back ("it", "its", "they", "that", "else"...) is searched twice, on its own and together with the conversation's topic question (the last one that stood on its own), and the results are merged. The model then sees the last two exchanges, which is enough to resolve "it" without confusing a 3B model.

**Sources.** Only chunks scoring within 0.15 of the best match and above 0.35 relevance are shown, so the list stays short, and a question the document can't answer shows no sources.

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
| `POST` | `/process-document` | multipart form, field `file` (PDF, max 50 MB) | `{"botResponse": "...", "filename": "...", "docId": "...", "pages": 3}` |
| `GET` | `/documents` | | `{"documents": [{"id", "name", "pages", "transcript": [{"question", "answer", "sources"}]}]}`, oldest first |
| `POST` | `/process-message` | JSON `{"userMessage": "...", "docId": "..."}` | `{"botResponse": "...", "sources": [{"page": 2, "snippet": "..."}]}` |
| `POST` | `/process-message-stream` | JSON `{"userMessage": "...", "docId": "..."}` | Newline-delimited JSON events, below |

`docId` picks which uploaded document to ask about. Without it, the most recent upload is used.

The stream sends one JSON object per line: first `{"type": "sources", "sources": [...]}`, then one `{"type": "token", "text": "..."}` per piece of the answer, then `{"type": "done", "answer": "..."}`. If the model fails mid-answer it sends `{"type": "error", "text": "..."}`.

```bash
curl -N -X POST localhost:8000/process-message-stream \
  -H "Content-Type: application/json" -d '{"userMessage": "Who leads the project?"}'
```

## Project layout

```
app.py              Flask routes
worker.py           RAG pipeline: load, split, embed, retrieve, answer
templates/          Chat page
Dockerfile          App image (Python 3.14, non-root user)
compose.yaml        App + Ollama + one-shot model download
```

## Limitations

- Documents and conversations are shared by everyone using the server; there are no user accounts. There's no way to remove a document yet.
- Follow-ups are recognised by words like "it" or "that". One that refers back without them ("and the budget?") is searched on its own, though the model still sees the last two exchanges.
- Scanned PDFs (images without a text layer) can't be read.
- Everything lives in memory, so restarting the server clears all documents and conversations.
