"""Load uploaded files into LangChain Document objects (one per page)."""
from io import BytesIO

from langchain_core.documents import Document
from pypdf import PdfReader


def load_file(name: str, data: bytes) -> list[Document]:
    """Turn raw file bytes into Documents, keeping source and page metadata."""
    lower = name.lower()
    docs: list[Document] = []

    if lower.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(page_content=text, metadata={"source": name, "page": page_no})
                )
    elif lower.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="ignore")
        if text.strip():
            docs.append(Document(page_content=text, metadata={"source": name, "page": 1}))
    else:
        raise ValueError(f"Unsupported file type: {name}")

    return docs
