"""Streamlit interface for uploading PDFs and chatting with cited answers."""
import asyncio
import copy
import hashlib
import os
import uuid

import streamlit as st

import config
from run import build
from retrieve import Retriever
from uploaded_documents import (
    MAX_UPLOAD_BYTES,
    CombinedRetriever,
    UploadedDocumentsRetriever,
    chunks_from_pdfs,
    format_conversation_question,
)


@st.cache_resource
def load_base_retriever():
    cfg = config.load()
    setting = "c400_k4_hybrid"
    cfg["retrieval"]["active_setting"] = setting
    s_cfg = dict(cfg["retrieval"]["settings"][setting])
    s_cfg["k"] = 6
    cfg["retrieval"]["settings"] = {setting: s_cfg}
    cfg["pipeline"]["understand_mode"] = "rules"
    return cfg, Retriever(cfg)


def upload_fingerprint(files):
    digest = hashlib.sha256()
    for uploaded in files:
        digest.update(uploaded.name.encode("utf-8"))
        digest.update(uploaded.getvalue())
    return digest.hexdigest()


async def answer(cfg, retriever, question, request_id, api_key=None):
    relay, client = await build(cfg, "real", retriever, api_key=api_key)
    try:
        return await relay.handle(
            request_id,
            question,
            "streamlit",
            write=False,
            trace_enabled=False,
        )
    finally:
        await client.close()


def main():
    st.set_page_config(page_title="Document RAG Chat", page_icon="📄")
    st.title("Research Paper Assistant")
    st.caption("Ask questions about the three included research papers, with source citations.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "uploaded_retriever" not in st.session_state:
        st.session_state.uploaded_retriever = None
    if "indexed_fingerprint" not in st.session_state:
        st.session_state.indexed_fingerprint = None
    if "indexed_names" not in st.session_state:
        st.session_state.indexed_names = []
    if "upload_widget_key" not in st.session_state:
        st.session_state.upload_widget_key = 0

    with st.sidebar:
        st.header("API & Model")
        api_key_input = st.text_input(
            "API Key",
            type="password",
            placeholder="Paste your API key",
            key="api_key_input",
            help="Kept only in your current browser session and never saved or logged.",
        )
        model_name_input = st.text_input(
            "Model name",
            placeholder="Enter Model name",
            key="model_name_input",
            help="Leave blank to use the default configured model.",
        )
        st.divider()
        st.header("Your documents")
        st.write("The three included research papers are already available in chat.")
        uploaded_files = st.file_uploader(
            "Add PDFs to this chat",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_upload_{st.session_state.upload_widget_key}",
            help="Text-based PDFs only. Maximum combined size: 50 MB.",
        )
    current_fingerprint = upload_fingerprint(uploaded_files) if uploaded_files else None
    with st.sidebar:
        if uploaded_files and st.button("Add PDFs to chat", type="primary", use_container_width=True):
            total_size = sum(len(file.getvalue()) for file in uploaded_files)
            if total_size > MAX_UPLOAD_BYTES:
                st.error("The combined PDF upload exceeds the 50 MB limit.")
            else:
                try:
                    with st.spinner("Reading PDFs and building their search index..."):
                        cfg, base_retriever = load_base_retriever()
                        chunks = chunks_from_pdfs(
                            [(file.name, file.getvalue()) for file in uploaded_files],
                            chunk_tokens=400,
                            overlap=50,
                            encoding=cfg["retrieval"]["tokenizer"],
                        )
                        st.session_state.uploaded_retriever = UploadedDocumentsRetriever(
                            cfg, chunks, base_retriever.embedder
                        )
                    st.session_state.indexed_fingerprint = current_fingerprint
                    st.session_state.indexed_names = list(dict.fromkeys(file.name for file in uploaded_files))
                    st.session_state.messages = []
                    st.success(f"Added {len(st.session_state.indexed_names)} PDF(s) to this chat.")
                except ValueError as exc:
                    st.error(str(exc))

        if st.session_state.indexed_names:
            st.caption("Added to this chat")
            for name in st.session_state.indexed_names:
                st.write(f"📄 {name}")
            if st.button("Remove added PDFs", use_container_width=True):
                st.session_state.uploaded_retriever = None
                st.session_state.indexed_fingerprint = None
                st.session_state.indexed_names = []
                st.session_state.messages = []
                st.session_state.upload_widget_key += 1
                st.rerun()
        st.divider()
        st.checkbox(
            "I understand questions use the configured model and may consume API quota.",
            key="api_usage_confirmed",
        )
        st.caption("Scanned PDFs need OCR before uploading.")
        if st.button("New chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if uploaded_files and current_fingerprint != st.session_state.indexed_fingerprint:
        st.sidebar.info("Selected PDFs are not indexed yet. Add them above to include them in search.")
    question = st.chat_input("Ask about the research papers or your added PDFs")
    if question:
        if not st.session_state.api_usage_confirmed:
            st.sidebar.warning("Confirm API usage before sending a question.")
            return
        cfg, base_retriever = load_base_retriever()
        config.load_env()
        effective_api_key = api_key_input.strip() or os.environ.get(cfg["real"]["api_key_env"], "")
        if not effective_api_key:
            st.sidebar.warning("Please paste your API key in the sidebar before sending a question.")
            return
        request_cfg = copy.deepcopy(cfg)
        selected_model = model_name_input.strip()
        if selected_model:
            request_cfg["models"]["draft"] = selected_model
            request_cfg["models"]["draft_fallback"] = selected_model
            request_cfg["models"]["small"] = selected_model
        contextual_question = format_conversation_question(st.session_state.messages, question)
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the PDFs and preparing a cited answer..."):
                try:
                    retriever = CombinedRetriever(base_retriever, st.session_state.uploaded_retriever)
                    outcome = asyncio.run(
                        answer(
                            request_cfg,
                            retriever,
                            contextual_question,
                            str(uuid.uuid4()),
                            api_key=effective_api_key,
                        )
                    )
                except SystemExit as exc:
                    st.error(str(exc))
                    return
            if outcome.reply:
                st.markdown(outcome.reply)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": outcome.reply,
                    "refused": outcome.refused,
                    "retracted": outcome.retracted,
                })
            else:
                st.error(f"Request failed ({outcome.status}). Check the configured model and API key.")


if __name__ == "__main__":
    main()
