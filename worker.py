"""RAG pipeline: index a PDF into Chroma and answer questions about it with Ollama."""
import logging
import os
import uuid

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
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
RETRIEVER_KWARGS = {"k": 6, "lambda_mult": 0.25}

PROMPT = ChatPromptTemplate.from_template(
    "Use the following pieces of context to answer the question at the end. "
    "If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\n"
    "{context}\n\n"
    "Question: {question}\n"
    "Helpful Answer:"
)

conversation_retrieval_chain = None
chat_history = []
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


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def process_document(document_path):
    """Load a PDF, split it into chunks, embed them, and build the QA chain."""
    global conversation_retrieval_chain, vector_store, chat_history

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

    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs=RETRIEVER_KWARGS)
    conversation_retrieval_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm_hub
        | StrOutputParser()
    )


def process_prompt(prompt):
    """Answer a question using the indexed document."""
    if conversation_retrieval_chain is None:
        return "Upload a PDF first, then ask me about it."

    answer = conversation_retrieval_chain.invoke(prompt)
    chat_history.append((prompt, answer))
    return answer


init_llm()
