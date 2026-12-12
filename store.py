"""Chunking, embedding and the FAISS vector index."""
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[Document]:
    """Split pages into overlapping chunks so retrieval returns focused context."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_index(
    chunks: list[Document], embedding_model: str = "text-embedding-3-small"
) -> FAISS:
    """Embed every chunk and store the vectors in an in-memory FAISS index."""
    embeddings = OpenAIEmbeddings(model=embedding_model)
    return FAISS.from_documents(chunks, embeddings)


def save_index(index: FAISS, path: str = "faiss_index") -> None:
    index.save_local(path)


def load_index(path: str = "faiss_index", embedding_model: str = "text-embedding-3-small") -> FAISS:
    embeddings = OpenAIEmbeddings(model=embedding_model)
    # The index is written by this app, so loading its pickle is safe.
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
