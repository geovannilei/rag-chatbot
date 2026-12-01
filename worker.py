"""RAG pipeline: index a PDF into Chroma and answer questions about it with Ollama."""
import logging
import os

from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# Ollama runs as its own service (see compose.yaml) and picks CPU/GPU itself.
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")

CHUNK_SIZE = 1024
CHUNK_OVERLAP = 64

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


def process_document(document_path):
    """Load a PDF, split it into chunks, embed them, and build the QA chain."""
    global conversation_retrieval_chain, vector_store, chat_history

    documents = PyPDFLoader(document_path).load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    texts = text_splitter.split_documents(documents)
    if not texts:
        raise ValueError("No extractable text in this PDF")
    logger.info("Loaded %s: %d page(s), %d chunk(s)", document_path, len(documents), len(texts))

    # Replace the previous document instead of mixing its chunks into the new one.
    if vector_store is not None:
        vector_store.delete_collection()
    vector_store = Chroma.from_documents(texts, embedding=embeddings)
    chat_history = []

    conversation_retrieval_chain = RetrievalQA.from_chain_type(
        llm=llm_hub,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 6, "lambda_mult": 0.25}),
        return_source_documents=False,
        input_key="question",
    )


def process_prompt(prompt):
    """Answer a question using the indexed document."""
    if conversation_retrieval_chain is None:
        return "Upload a PDF first, then ask me about it."

    output = conversation_retrieval_chain.invoke({"question": prompt, "chat_history": chat_history})
    answer = output["result"]
    chat_history.append((prompt, answer))
    return answer


init_llm()
