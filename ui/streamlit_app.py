import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

API_BASE_URL = os.environ.get("RAG_API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="RAG Chatbot UI", layout="centered")
st.title("RAG Chatbot UI")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


def _post_upload(pdf_bytes: bytes, filename: str) -> dict:
    resp = requests.post(
        f"{API_BASE_URL}/upload",
        files={"file": (filename, pdf_bytes, "application/pdf")},
        timeout=60,
    )
    if resp.status_code >= 400:
        raise RuntimeError(resp.json().get("detail", resp.text))
    return resp.json()


def _post_query(question: str) -> dict:
    resp = requests.post(
        f"{API_BASE_URL}/query",
        json={"question": question},
        timeout=60,
    )
    if resp.status_code >= 400:
        raise RuntimeError(resp.json().get("detail", resp.text))
    return resp.json()


with st.sidebar:
    st.subheader("Backend")
    st.code(API_BASE_URL)
    st.caption("Set `RAG_API_BASE_URL` to point the UI at your API.")

st.subheader("1) Upload PDF")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
if uploaded is not None:
    col1, col2 = st.columns([1, 3], vertical_alignment="center")
    with col1:
        upload_clicked = st.button("Upload", type="primary", use_container_width=True)
    with col2:
        st.caption(f"Selected: `{uploaded.name}`")

    if upload_clicked:
        try:
            with st.spinner("Uploading and extracting text..."):
                result = _post_upload(uploaded.getvalue(), uploaded.name)
            st.session_state.uploaded_filename = result.get("filename")
            st.success(
                f"Uploaded `{result.get('filename')}` (extracted {result.get('text_length')} characters)."
            )
        except Exception as exc:
            st.error(str(exc))

st.divider()
st.subheader("2) Ask questions")

if not st.session_state.uploaded_filename:
    st.info("Upload a PDF first.")
else:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant" and m.get("sources"):
                with st.expander("Sources", expanded=False):
                    for i, src in enumerate(m["sources"], start=1):
                        st.markdown(f"**Source {i}**")
                        st.code(src)

    question = st.chat_input("Ask a question about the uploaded document…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        try:
            with st.spinner("Thinking..."):
                rag = _post_query(question)
            answer = rag.get("answer", "")
            sources = rag.get("sources", [])

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
            with st.chat_message("assistant"):
                st.markdown(answer)
                if sources:
                    with st.expander("Sources", expanded=False):
                        for i, src in enumerate(sources, start=1):
                            st.markdown(f"**Source {i}**")
                            st.code(src)
        except Exception as exc:
            st.error(str(exc))
