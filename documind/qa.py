"""Retrieval + answer generation with a grounded prompt."""
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

SYSTEM_PROMPT = """You are DocuMind, an assistant that answers questions using ONLY the \
context excerpts provided below.

Rules:
- If the answer is not in the context, say "I couldn't find that in the uploaded documents." \
Do not guess or use outside knowledge.
- Be concise and accurate. Use bullet points for lists.
- Mention the source file and page for key facts, like (report.pdf, p. 3).

Context:
{context}
"""


def retrieve(index: FAISS, question: str, k: int = 4):
    """Return the k most similar chunks to the question."""
    return index.similarity_search(question, k=k)


def _format_context(chunks) -> str:
    parts = []
    for c in chunks:
        meta = c.metadata
        parts.append(f"[{meta.get('source')}, p. {meta.get('page')}]\n{c.page_content}")
    return "\n\n---\n\n".join(parts)


def answer_question(
    index: FAISS,
    question: str,
    history: list[dict] | None = None,
    model: str = "gpt-4o-mini",
    k: int = 4,
):
    """Answer a question from the indexed documents. Returns (answer, sources)."""
    chunks = retrieve(index, question, k)

    messages = [SystemMessage(content=SYSTEM_PROMPT.format(context=_format_context(chunks)))]
    # Keep the last few turns so follow-up questions make sense.
    for turn in (history or [])[-6:]:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(cls(content=turn["content"]))
    messages.append(HumanMessage(content=question))

    llm = ChatOpenAI(model=model, temperature=0)
    reply = llm.invoke(messages).content

    sources = [
        {
            "source": c.metadata.get("source", "unknown"),
            "page": c.metadata.get("page", "?"),
            "snippet": c.page_content[:300].replace("\n", " ") + "...",
        }
        for c in chunks
    ]
    return reply, sources
