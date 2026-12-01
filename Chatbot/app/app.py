import os

import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

# Must be the FIRST Streamlit command in the script
st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="centered")

# ---------- Config (set via app.yaml) ----------
VS_INDEX = os.environ["VS_INDEX"]            # e.g. rag_chatbot_dev.bronze.rag_chatbot_index
LLM_ENDPOINT = os.environ["LLM_ENDPOINT"]    # e.g. databricks-meta-llama-3-3-70b-instruct
TEXT_COLUMN = os.getenv("TEXT_COLUMN", "chunk_text")   # column holding the chunk text
SOURCE_COLUMN = os.getenv("SOURCE_COLUMN", "source")   # column holding the PDF name / path

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided "
    "PDF context. If the answer is not in the context, say you couldn't find it "
    "in the documents. Be concise and mention the source document when useful."
)

# ---------- Clients ----------
@st.cache_resource
def get_client() -> WorkspaceClient:
    # Inside Databricks Apps, auth is picked up automatically from the environment.
    return WorkspaceClient()


w = get_client()


# ---------- RAG helpers ----------
def retrieve(query: str, k: int = 4) -> list[dict]:
    """Query the Vector Search index and return a list of chunk dicts."""
    res = w.vector_search_indexes.query_index(
        index_name=VS_INDEX,
        columns=[TEXT_COLUMN, SOURCE_COLUMN],
        query_text=query,
        num_results=k,
    )
    if not res.result or not res.result.data_array:
        return []
    cols = [c.name for c in res.manifest.columns]
    return [dict(zip(cols, row)) for row in res.result.data_array]


def generate(question: str, chunks: list[dict], history: list[dict]) -> str:
    """Call the LLM serving endpoint with retrieved context + recent chat history."""
    context = "\n\n".join(
        f"[Source: {c.get(SOURCE_COLUMN, 'unknown')}]\n{c.get(TEXT_COLUMN, '')}"
        for c in chunks
    )

    messages = [ChatMessage(role=ChatMessageRole.SYSTEM, content=SYSTEM_PROMPT)]
    # Keep the last few turns for follow-up questions
    for m in history[-6:]:
        role = ChatMessageRole.USER if m["role"] == "user" else ChatMessageRole.ASSISTANT
        messages.append(ChatMessage(role=role, content=m["content"]))
    messages.append(
        ChatMessage(
            role=ChatMessageRole.USER,
            content=f"Context:\n{context}\n\nQuestion: {question}",
        )
    )

    resp = w.serving_endpoints.query(
        name=LLM_ENDPOINT,
        messages=messages,
        max_tokens=800,
        temperature=0.1,
    )
    return resp.choices[0].message.content


# ---------- UI ----------
st.title("📄 PDF Chatbot")
st.caption("Ask questions about your PDF documents.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks to retrieve", 1, 10, 4)
    show_sources = st.toggle("Show sources", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption(f"Index: `{VS_INDEX}`")
    st.caption(f"LLM: `{LLM_ENDPOINT}`")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(chunks: list[dict]):
    with st.expander(f"Sources ({len(chunks)})"):
        for i, c in enumerate(chunks, 1):
            st.markdown(f"**{i}. {c.get(SOURCE_COLUMN, 'unknown')}**")
            st.caption(str(c.get(TEXT_COLUMN, ""))[:500] + "...")


# Replay history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if show_sources and m.get("sources"):
            render_sources(m["sources"])

# New input
if prompt := st.chat_input("Ask something about your PDFs..."):
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                chunks = retrieve(prompt, k=top_k)
            if not chunks:
                answer = "I couldn't find anything relevant in the documents."
            else:
                with st.spinner("Generating answer..."):
                    answer = generate(prompt, chunks, history)
            st.markdown(answer)
            if show_sources and chunks:
                render_sources(chunks)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": chunks}
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
