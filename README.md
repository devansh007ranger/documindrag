# DocuMind – RAG-Based Document Q&A Assistant

Ask questions about your PDFs and text files in plain English. DocuMind uses
Retrieval-Augmented Generation (RAG): it finds the most relevant passages in your
documents and gives them to an LLM, so answers stay grounded in your files and cite
their source.

**Tech stack:** Python, LangChain, FAISS, OpenAI API, Streamlit

## How it works

1. **Load**: PDFs/TXT/MD are read page by page (`documind/loader.py`).
2. **Chunk**: pages are split into overlapping chunks (`documind/store.py`).
3. **Embed + index**: each chunk is embedded with OpenAI embeddings and stored in a FAISS vector index.
4. **Retrieve**: your question is embedded and the top-k most similar chunks are fetched.
5. **Generate**: the chunks and recent chat history go to the LLM with a prompt that forbids
   answering from outside the context (`documind/qa.py`). This cuts down hallucinations.
6. **Cite**: the UI shows the source file, page and snippet for every answer.

## Setup

```bash
git clone https://github.com/devansh007ranger/documind.git
cd documind
python -m venv venv
venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env       # Mac/Linux: cp .env.example .env
```

Open `.env` and set your `OPENAI_API_KEY`, then run:

```bash
streamlit run app.py
```

## Usage

1. Upload one or more documents in the sidebar and click **Process documents**.
2. Ask questions in the chat box.
3. Expand **Sources** under an answer to check where it came from.

## Project structure

```
documind/
├── app.py                # Streamlit interface
├── documind/
│   ├── loader.py         # file -> Documents
│   ├── store.py          # chunking, embeddings, FAISS index
│   └── qa.py             # retrieval + prompt + LLM call
├── requirements.txt
└── .env.example
```

## Possible improvements

- OCR support for scanned PDFs
- Persist the FAISS index between sessions (`save_index` / `load_index` already exist)
- Re-ranking and hybrid (keyword + vector) search
- Streaming responses
