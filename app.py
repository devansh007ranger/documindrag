"""DocuMind - Streamlit UI for asking questions about your documents."""
import os

import streamlit as st
from dotenv import load_dotenv

from documind.loader import load_file
from documind.qa import answer_question
from documind.store import build_index, chunk_documents

load_dotenv()

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")
st.title("📄 DocuMind")
st.caption("Upload documents and ask questions in natural language. Answers are grounded in your files.")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    st.stop()

# ---------- Sidebar: upload + settings ----------
with st.sidebar:
    st.header("1. Upload documents")
    files = st.file_uploader(
        "PDF, TXT or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    st.header("2. Settings")
    chunk_size = st.slider("Chunk size (characters)", 300, 2000, 1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 150, step=50)
    top_k = st.slider("Chunks retrieved per question", 1, 10, 4)
    model = st.selectbox("Chat model", ["gpt-4o-mini", "gpt-4o"], index=0)

    if st.button("Process documents", type="primary", disabled=not files):
        with st.spinner("Reading, chunking and embedding..."):
            docs = []
            for f in files:
                try:
                    docs.extend(load_file(f.name, f.getvalue()))
                except ValueError as exc:
                    st.warning(str(exc))
            if not docs:
                st.error("No readable text found. Scanned PDFs need OCR first.")
            else:
                chunks = chunk_documents(docs, chunk_size, chunk_overlap)
                st.session_state.index = build_index(chunks)
                st.session_state.messages = []
                st.success(f"Indexed {len(chunks)} chunks from {len(files)} file(s).")

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}**, page {s['page']}\n\n> {s['snippet']}")

question = st.chat_input("Ask something about your documents...")
if question:
    if "index" not in st.session_state:
        st.info("Upload and process at least one document first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            reply, sources = answer_question(
                st.session_state.index,
                question,
                history=st.session_state.messages[:-1],
                model=model,
                k=top_k,
            )
        st.markdown(reply)
        with st.expander("Sources"):
            for s in sources:
                st.markdown(f"**{s['source']}**, page {s['page']}\n\n> {s['snippet']}")

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )
