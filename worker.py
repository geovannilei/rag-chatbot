"""RAG pipeline: index a PDF into Chroma and answer questions about it with Ollama."""
import logging
import os
import re
import uuid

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

chat_history = []        # list of (question, answer)
llm_hub = None
embeddings = None
vector_store = None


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


def load_pdf(path):
    """Read a PDF into one Document per page that has text."""
    name = os.path.basename(path)
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Document(page_content=text, metadata={"source": name, "page": number}))
    return pages


def process_document(document_path):
    """Load a PDF, split it into chunks, embed them, and make it the active document."""
    global vector_store, chat_history

    pages = load_pdf(document_path)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = text_splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No extractable text in this PDF")
    logger.info("Loaded %s: %d page(s) with text, %d chunk(s)", document_path, len(pages), len(chunks))

    # Replace the previous document instead of mixing its chunks into the new one.
    if vector_store is not None:
        vector_store.delete_collection()
    vector_store = Chroma.from_documents(
        chunks, embedding=embeddings, collection_name=f"doc-{uuid.uuid4().hex}"
    )
    chat_history = []


def _history_messages():
    messages = []
    for question, answer in chat_history[-HISTORY_TURNS:]:
        messages += [("human", question), ("ai", answer)]
    return messages


def is_follow_up(question):
    return bool(FOLLOW_UP_WORDS.search(question))


def search_queries(question):
    """The searches to run. A follow-up is also searched with the conversation's topic:
    the most recent question that stood on its own."""
    queries = [question]
    if chat_history and is_follow_up(question):
        topic = next((q for q, _ in reversed(chat_history) if not is_follow_up(q)), chat_history[-1][0])
        queries.append(f"{topic} {question}")
        logger.info("Follow-up detected; also searching with %r", queries[-1])
    return queries


def retrieve(question):
    """Chunks for a question as (doc, score) pairs, best first, merged across searches."""
    best = {}
    for query in search_queries(question):
        for doc, score in vector_store.similarity_search_with_relevance_scores(query, k=PER_QUERY_K):
            key = doc.id or (doc.metadata.get("page"), doc.page_content[:80])
            if key not in best or score > best[key][1]:
                best[key] = (doc, score)
    return sorted(best.values(), key=lambda pair: pair[1], reverse=True)[:CONTEXT_K]


def _format_context(docs):
    return "\n\n".join(f"[page {doc.metadata.get('page', '?')}]\n{doc.page_content}" for doc in docs)


def _sources(scored):
    """Pages that clearly matched the question, best first, with a short quote."""
    if not scored:
        return []
    cutoff = max(SOURCE_MIN_SCORE, scored[0][1] - SOURCE_MARGIN)
    seen, sources = set(), []
    for doc, score in scored:
        if score < cutoff:
            continue
        page = doc.metadata.get("page")
        if page in seen:
            continue
        seen.add(page)
        text = " ".join(doc.page_content.split())
        snippet = text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"
        sources.append({"page": page, "snippet": snippet})
    return sources


def stream_answer(question):
    """Yield events for one question: sources first, then answer tokens, then done.

    Events: {"type": "sources", "sources": [...]}, {"type": "token", "text": "..."},
            {"type": "done", "answer": "..."}
    """
    if vector_store is None:
        message = "Upload a PDF first, then ask me about it."
        yield {"type": "token", "text": message}
        yield {"type": "done", "answer": message}
        return

    history = _history_messages()
    scored = retrieve(question)
    docs = [doc for doc, _ in scored]
    yield {"type": "sources", "sources": _sources(scored)}

    parts = []
    chain = ANSWER_PROMPT | llm_hub | StrOutputParser()
    for token in chain.stream({"context": _format_context(docs), "history": history, "question": question}):
        parts.append(token)
        yield {"type": "token", "text": token}

    answer = "".join(parts).strip()
    chat_history.append((question, answer))
    yield {"type": "done", "answer": answer}


def process_prompt(question):
    """Answer a question in one go. Returns {"answer": str, "sources": list}."""
    result = {"answer": "", "sources": []}
    for event in stream_answer(question):
        if event["type"] == "sources":
            result["sources"] = event["sources"]
        elif event["type"] == "done":
            result["answer"] = event["answer"]
    return result


init_llm()
