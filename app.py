# app.py

import streamlit as st

from rag_engine import RagEngine


st.set_page_config(page_title="AmbedkarGPT", page_icon="📜")


@st.cache_resource
def load_engine():
    """Load the RAG engine once, so the models are not reloaded on every question."""
    return RagEngine()


def show_sources(sources):
    """Show the retrieved passages in a collapsed box under the answer."""
    with st.expander("View source passages"):
        for doc in sources:
            st.markdown(f"**Page {doc.metadata['page']}**")
            st.write(doc.page_content[:500] + "...")


st.title("AmbedkarGPT")
st.write(
    "Ask a question about Dr. B. R. Ambedkar's speeches and writings. "
    "Answers use only the text of the book and cite page numbers."
)

with st.sidebar:
    st.header("Options")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

engine = load_engine()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show the earlier conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message["sources"])

# Handle a new question
question = st.chat_input("Ask a question about Ambedkar's speeches...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the speeches and writing an answer..."):
            result = engine.ask(question)
        st.markdown(result["answer"])
        show_sources(result["sources"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })