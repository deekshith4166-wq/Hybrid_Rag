import streamlit as st
import os
import tempfile
from rag_engine import HybridRAGEngine

st.set_page_config(page_title="Hybrid RAG Chatbot", layout="wide")

st.title("📄 Hybrid RAG Chatbot")

if "engine" not in st.session_state:
    st.session_state.engine = HybridRAGEngine()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar
with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

    if uploaded_file and st.button("Process"):
        with st.spinner("Processing..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                st.session_state.engine.process_pdf(tmp_path)
                st.success(f"✅ {uploaded_file.name} ready")
                st.session_state.chat_history = []
                os.remove(tmp_path)
            except Exception as e:
                st.error(str(e))

# Chat UI
if st.session_state.engine.retriever:

    st.info(f"📄 File: {st.session_state.engine.processed_file}")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask something..."):

        st.session_state.chat_history.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.engine.query(prompt)

                if "couldn't find" in response:
                    st.warning(response)
                else:
                    st.markdown(response)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response
                })

else:
    st.warning("Upload and process a PDF first.")

st.divider()
st.caption("⚡ Hybrid RAG | Hallucination-Free AI")