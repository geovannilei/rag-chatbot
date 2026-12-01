"""RAG pipeline: index PDFs into Chroma and answer questions about them with Ollama.

Each uploaded PDF is its own document with its own vector collection and conversation,
so users can switch between documents without losing either.
"""
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# Ollama runs as its own service (see compose.yaml) and picks CPU/GPU itself.
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")

CHUNK_SIZE = 1024
CHUNK_OVERLAP = 64
PER_QUERY_K = 6          # chunks fetched per search
CONTEXT_K = 6            # chunks given to the model
SOURCE_MIN_SCORE = 0.35  # below this a chunk is not shown as a source...
SOURCE_MARGIN = 0.15     # ...nor if it scores this far below the best chunk
HISTORY_TURNS = 2        # past question/answer pairs the model sees (more confuses 3B models)
SNIPPET_CHARS = 220      # length of the quote shown for each source

NO_ANSWER = "The document doesn't say."
UPLOAD_FIRST = "Upload a PDF first, then ask me about it."
DOC_GONE = "That document isn't loaded anymore (the server may have restarted). Upload it again."

# Words that make a question lean on an earlier one ("when does *it* launch?").
# Small local models are unreliable at rewriting follow-ups (they answer or copy the
# example's wording), so follow-ups are detected here and searched both on their own
# and together with the conversation's topic question; the answer prompt then sees
# the recent conversation.
FOLLOW_UP_WORDS = re.compile(
    r"\b(it|its|it's|they|them|their|theirs|he|him|his|she|her|hers|this|that|these|those|"
    r"there|then|else|also|too|same|another|other|more|above|previous|earlier)\b",
    re.IGNORECASE,
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a document using only the excerpts below. "
     "Each excerpt starts with its page number. "
     f"If the excerpts don't contain the answer, reply exactly: \"{NO_ANSWER}\" "
     "Do not use outside knowledge. Keep answers concise.\n\n"
     "Excerpts:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


@dataclass
class LoadedDocument:
    id: str
    name: str
    pages: int
    vector_store: Chroma
    # Each turn: {"question": str, "answer": str, "sources": [{"page", "snippet"}]}
    transcript: list = field(default_factory=list)

    def summary(self, with_transcript=False):
        info = {"id": self.id, "name": self.name, "pages": self.pages}
        if with_transcript:
            info["transcript"] = self.transcript
        return info


documents = {}           # id -> LoadedDocument, in upload order
_documents_lock = threading.Lock()
llm_hub = None
embeddings = None


def init_llm():
    """Create the chat model and the embedding model clients."""
    global llm_hub, embeddings

    llm_hub = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        num_predict=256,  # max tokens per answer
        temperature=0.1,
    )
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    logger.info("Using LLM %s and embeddings %s at %s", OLLAMA_MODEL, OLLAMA_EMBED_MODEL, OLLAMA_BASE_URL)


def load_pdf(path, name):
    """Read a PDF into one Document per page that has text. Returns (pages, total_pages)."""
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Document(page_content=text, metadata={"source": name, "page": number}))
    return pages, len(reader.pages)


def process_document(document_path, name=None):
    """Index a PDF as a new document and return its summary {"id", "name", "pages"}."""
    name = name or os.path.basename(document_path)
    pages, total_pages = load_pdf(document_path, name)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = text_splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No extractable text in this PDF")

    doc_id = uuid.uuid4().hex
    vector_store = Chroma.from_documents(chunks, embedding=embeddings, collection_name=f"doc-{doc_id}")
    loaded = LoadedDocument(id=doc_id, name=name, pages=total_pages, vector_store=vector_store)
    with _documents_lock:
        documents[doc_id] = loaded
    logger.info("Loaded %s as %s: %d page(s), %d chunk(s)", name, doc_id, total_pages, len(chunks))
    return loaded.summary()


def list_documents():
    """All loaded documents, oldest first, with their conversations."""
    with _documents_lock:
        return [doc.summary(with_transcript=True) for doc in documents.values()]


def get_document(doc_id=None):
    """The requested document, or the most recent upload when no id is given."""
    with _documents_lock:
        if doc_id:
            return documents.get(doc_id)
        return next(reversed(documents.values()), None)


def is_follow_up(question):
    return bool(FOLLOW_UP_WORDS.search(question))


def search_queries(doc, question):
    """The searches to run. A follow-up is also searched with the conversation's topic:
    the most recent question that stood on its own."""
    queries = [question]
    asked = [turn["question"] for turn in doc.transcript]
    if asked and is_follow_up(question):
        topic = next((q for q in reversed(asked) if not is_follow_up(q)), asked[-1])
        queries.append(f"{topic} {question}")
        logger.info("Follow-up detected; also searching with %r", queries[-1])
    return queries


def retrieve(doc, question):
    """Chunks for a question as (chunk, score) pairs, best first, merged across searches."""
    best = {}
    for query in search_queries(doc, question):
        for chunk, score in doc.vector_store.similarity_search_with_relevance_scores(query, k=PER_QUERY_K):
            key = chunk.id or (chunk.metadata.get("page"), chunk.page_content[:80])
            if key not in best or score > best[key][1]:
                best[key] = (chunk, score)
    return sorted(best.values(), key=lambda pair: pair[1], reverse=True)[:CONTEXT_K]


def _history_messages(doc):
    messages = []
    for turn in doc.transcript[-HISTORY_TURNS:]:
        messages += [("human", turn["question"]), ("ai", turn["answer"])]
    return messages


def _format_context(chunks):
    return "\n\n".join(f"[page {c.metadata.get('page', '?')}]\n{c.page_content}" for c in chunks)


def _sources(scored):
    """Pages that clearly matched the question, best first, with a short quote."""
    if not scored:
        return []
    cutoff = max(SOURCE_MIN_SCORE, scored[0][1] - SOURCE_MARGIN)
    seen, sources = set(), []
    for chunk, score in scored:
        if score < cutoff:
            continue
        page = chunk.metadata.get("page")
        if page in seen:
            continue
        seen.add(page)
        text = " ".join(chunk.page_content.split())
        snippet = text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"
        sources.append({"page": page, "snippet": snippet})
    return sources


def stream_answer(question, doc_id=None):
    """Yield events for one question about one document: sources, answer tokens, done.

    Events: {"type": "sources", "sources": [...]}, {"type": "token", "text": "..."},
            {"type": "done", "answer": "..."}
    """
    doc = get_document(doc_id)
    if doc is None:
        message = DOC_GONE if doc_id else UPLOAD_FIRST
        yield {"type": "token", "text": message}
        yield {"type": "done", "answer": message}
        return

    history = _history_messages(doc)
    scored = retrieve(doc, question)
    sources = _sources(scored)
    yield {"type": "sources", "sources": sources}

    parts = []
    chain = ANSWER_PROMPT | llm_hub | StrOutputParser()
    context = _format_context([chunk for chunk, _ in scored])
    for token in chain.stream({"context": context, "history": history, "question": question}):
        parts.append(token)
        yield {"type": "token", "text": token}

    answer = "".join(parts).strip()
    doc.transcript.append({"question": question, "answer": answer, "sources": sources})
    yield {"type": "done", "answer": answer}


def process_prompt(question, doc_id=None):
    """Answer a question in one go. Returns {"answer": str, "sources": list}."""
    result = {"answer": "", "sources": []}
    for event in stream_answer(question, doc_id):
        if event["type"] == "sources":
            result["sources"] = event["sources"]
        elif event["type"] == "done":
            result["answer"] = event["answer"]
    return result


init_llm()
