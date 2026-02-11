from typing import List, Tuple

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from config import config, logger

DEFAULT_MAX_RETRIES = 3


def create_embeddings(model: str = None, max_retries: int = DEFAULT_MAX_RETRIES) -> OpenAIEmbeddings:
    """Create OpenAI embeddings instance with retry support.

    Args:
        model: Embedding model name. Defaults to config value.
        max_retries: Maximum number of retries for API calls.

    Returns:
        Configured OpenAIEmbeddings instance.
    """
    model = model or config.EMBEDDING_MODEL
    return OpenAIEmbeddings(model=model, max_retries=max_retries)


def load_documents(corpus_path: str = None) -> List[Document]:
    """Load markdown documents from the corpus directory.

    Args:
        corpus_path: Path to the corpus directory. Defaults to config value.

    Returns:
        List of loaded documents.
    """
    corpus_path = corpus_path or config.CORPUS_PATH

    loader = DirectoryLoader(
        corpus_path,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()

    logger.info(f"Loaded {len(documents)} documents from {corpus_path}")
    return documents


def create_chunks(
    documents: List[Document],
    chunk_size: int = None,
    chunk_overlap: int = None,
    separator: str = None,
) -> List[Document]:
    """Split documents into chunks using article-based separators.

    Uses CharacterTextSplitter to split on article headings, preserving
    complete legal articles. Small consecutive articles are merged up to
    chunk_size.

    Args:
        documents: List of documents to chunk.
        chunk_size: Maximum chunk size in characters. Defaults to config value.
        chunk_overlap: Overlap between chunks. Defaults to config value.
        separator: Text separator for splitting. Defaults to config value.

    Returns:
        List of chunked documents.
    """
    chunk_size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    chunk_overlap = chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP
    separator = separator or config.CHUNK_SEPARATOR

    splitter = CharacterTextSplitter(
        separator=separator,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator=True,
    )

    chunks = splitter.split_documents(documents)

    logger.info(f"Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks


def create_vectorstore(
    chunks: List[Document],
    embeddings: OpenAIEmbeddings = None,
    collection_name: str = "legal_docs",
) -> Chroma:
    """Create a ChromaDB vectorstore from document chunks.

    Args:
        chunks: List of document chunks to store.
        embeddings: OpenAI embeddings instance. Created if not provided.
        collection_name: Name of the ChromaDB collection.

    Returns:
        ChromaDB vectorstore instance.
    """
    if embeddings is None:
        embeddings = create_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
    )

    logger.info(f"Created vectorstore with {get_vectorstore_count(vectorstore)} chunks")
    return vectorstore


def get_vectorstore_count(vectorstore: Chroma) -> int:
    """Get the number of documents in the vectorstore.

    Args:
        vectorstore: ChromaDB vectorstore instance.

    Returns:
        Number of documents in the collection, or -1 if count unavailable.
    """
    # Try multiple approaches for compatibility across LangChain/ChromaDB versions
    try:
        # Preferred: internal _collection API (may change in future versions)
        return vectorstore._collection.count()
    except AttributeError:
        pass

    try:
        # Fallback: try get() with no filters and count results
        result = vectorstore.get()
        if result and "ids" in result:
            return len(result["ids"])
    except Exception:
        pass

    # Last resort: return -1 to indicate count unavailable
    logger.warning("Unable to determine vectorstore count - API may have changed")
    return -1


def ingest_documents(
    corpus_path: str = None,
    chunk_size: int = None,
    chunk_overlap: int = None,
    collection_name: str = "legal_docs",
) -> Tuple[Chroma, List[Document]]:
    """Full ingestion pipeline: load, chunk, and store documents.

    Args:
        corpus_path: Path to the corpus directory.
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Overlap between chunks.
        collection_name: Name of the ChromaDB collection.

    Returns:
        Tuple of (vectorstore, chunks) for inspection and retrieval.
    """
    config.validate_required()

    # Create shared embeddings instance with retry support
    embeddings = create_embeddings()

    # Load documents
    documents = load_documents(corpus_path)

    # Create chunks by article separator
    chunks = create_chunks(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # Store in ChromaDB
    vectorstore = create_vectorstore(
        chunks,
        embeddings=embeddings,
        collection_name=collection_name,
    )

    return vectorstore, chunks


if __name__ == "__main__":
    # Test ingestion
    vectorstore, chunks = ingest_documents()
    logger.info(f"Ingestion complete. Total chunks: {get_vectorstore_count(vectorstore)}")
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        logger.info(f"  Chunk {i+1}: {len(chunk.page_content)} chars | {source}")
        logger.info(f"    {chunk.page_content[:80]}...")
