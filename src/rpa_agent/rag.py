"""Runbook search (RAG): runbook files -> chunks -> embeddings -> Chroma retriever."""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .logging_setup import app_logger


def _embeddings():
    if config.EMBEDDINGS_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=config.OPENAI_EMBED_MODEL)
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=config.OLLAMA_EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)


def load_runbooks() -> list[Document]:
    return [
        Document(page_content=path.read_text(), metadata={"source": path.name})
        for path in sorted(config.RUNBOOK_DIR.glob("*"))
        if path.suffix in {".md", ".txt"}
    ]


@lru_cache(maxsize=1)
def get_runbook_retriever() -> VectorStoreRetriever:
    """Build the in-memory index once per process; restart the app to pick up runbook changes."""
    docs = load_runbooks()
    if not docs:
        raise RuntimeError(f"No runbooks found in {config.RUNBOOK_DIR}. Run: python -m rpa_agent seed")
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings(),
        ids=[f"{c.metadata['source']}-{i}" for i, c in enumerate(chunks)],
        collection_name="rpa_runbooks",
    )
    app_logger.info("runbooks_indexed runbooks=%d chunks=%d", len(docs), len(chunks))
    # A retriever (rather than the store) shows up as a retrieval step in logs and traces
    return store.as_retriever(search_kwargs={"k": 3})
