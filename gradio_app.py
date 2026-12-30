"""Gradio interface for free Hugging Face Spaces deployment (same RAG backend as app.py)."""
import asyncio
import copy
import os
import threading
import uuid
from pathlib import Path

import gradio as gr

try:
    import spaces

    @spaces.GPU
    def _zerogpu_register():
        """Satisfies Hugging Face ZeroGPU startup check (RAG runs on CPU + external API)."""
        return "ok"
except ImportError:
    pass

import config
import fetch_papers
import index as idx
from retrieve import Retriever
from run import build
from uploaded_documents import (
    MAX_UPLOAD_BYTES,
    CombinedRetriever,
    UploadedDocumentsRetriever,
    chunks_from_pdfs,
    format_conversation_question,
)

SETTING = "c400_k4_hybrid"
_INIT_LOCK = threading.Lock()
_BASE_CFG = None
_BASE_RETRIEVER = None

CUSTOM_CSS = """
body, .gradio-container {
    background-color: #0e1117 !important;
    color: #fafafa !important;
}
#sidebar-col {
    background-color: #1f222a !important;
    border-radius: 12px !important;
    padding: 18px !important;
    border: 1px solid #2e323c !important;
}
#main-col {
    padding: 8px 18px !important;
}
#chat-window {
    background-color: #0e1117 !important;
    border: 1px solid #2e323c !important;
    border-radius: 10px !important;
}
.gradio-container input, .gradio-container textarea {
    background-color: #0e1117 !important;
    color: #fafafa !important;
    border-color: #3a3f4b !important;
}
#key-status {
    font-size: 0.85em !important;
    margin-top: -6px !important;
}
"""


def _ensure_base_index(cfg):
    """Download the 3 arXiv papers and build the c400_o50 FAISS index on first startup."""
    chunks_file = idx.index_dir(400, 50) / "chunks.json"
    faiss_file = idx.faiss_path(400, 50)
    if chunks_file.exists() and faiss_file.exists():
        return
    fetch_papers.main()
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(cfg["retrieval"]["embed_model"], device="cpu")
    idx.build_index(cfg, 400, 50, embedder)


def load_base_retriever():
    global _BASE_CFG, _BASE_RETRIEVER
    if _BASE_RETRIEVER is not None:
        return _BASE_CFG, _BASE_RETRIEVER
    with _INIT_LOCK:
        if _BASE_RETRIEVER is not None:
            return _BASE_CFG, _BASE_RETRIEVER
        cfg = config.load()
        cfg["retrieval"]["active_setting"] = SETTING
        s_cfg = dict(cfg["retrieval"]["settings"][SETTING])
        s_cfg["k"] = 6
        cfg["retrieval"]["settings"] = {SETTING: s_cfg}
        cfg["pipeline"]["understand_mode"] = "rules"
        _ensure_base_index(cfg)
        _BASE_CFG = cfg
        _BASE_RETRIEVER = Retriever(cfg)
        return _BASE_CFG, _BASE_RETRIEVER


async def _run_answer(cfg, retriever, question, request_id, api_key):
    relay, client = await build(cfg, "real", retriever, api_key=api_key)
    try:
        return await relay.handle(
            request_id,
            question,
            "gradio",
            write=False,
            trace_enabled=False,
        )
    finally:
        await client.close()


def _format_history_for_context(history):
    return [
        {
            "role": m["role"],
            "content": m["content"],
            "refused": m.get("refused", False),
            "retracted": m.get("retracted", False),
        }
        for m in (history or [])
    ]


def _to_chatbot_messages(history):
    return [{"role": m["role"], "content": m["content"]} for m in (history or [])]


def sync_api_key(val):
    cleaned = (val or "").strip()
    if cleaned:
        return cleaned, "✓ API key ready (kept in this session only)"
    return "", "⚠ No API key entered yet"


def sync_model_name(val):
    return (val or "").strip()


def add_pdfs(files):
    if not files:
        return None, [], "Please select one or more text-based PDFs first.", []
    file_pairs = []
    total_size = 0
    for item in files:
        path = Path(item if isinstance(item, str) else item.name)
        data = path.read_bytes()
        total_size += len(data)
        file_pairs.append((path.name, data))
    if total_size > MAX_UPLOAD_BYTES:
        return None, [], "Error: The combined PDF upload exceeds the 50 MB limit.", []
    try:
        cfg, base_retriever = load_base_retriever()
        chunks = chunks_from_pdfs(
            file_pairs,
            chunk_tokens=400,
            overlap=50,
            encoding=cfg["retrieval"]["tokenizer"],
        )
        uploaded_retriever = UploadedDocumentsRetriever(cfg, chunks, base_retriever.embedder)
        names = list(dict.fromkeys(name for name, _ in file_pairs))
        status = "Added to this chat:\n" + "\n".join(f"- {n}" for n in names)
        return uploaded_retriever, names, status, []
    except ValueError as exc:
        return None, [], f"Error: {exc}", []


def remove_pdfs():
    return None, [], None, "Using the three included research papers only.", []


def send_message(
    question,
    history,
    api_key,
    api_key_state,
    model_name,
    model_name_state,
    confirmed,
    uploaded_retriever,
):
    question = (question or "").strip()
    history = list(history or [])
    if not question:
        return "", _to_chatbot_messages(history), history, ""
    if not confirmed:
        return question, _to_chatbot_messages(history), history, "Confirm API usage before sending a question."

    cfg, base_retriever = load_base_retriever()
    config.load_env()
    effective_api_key = (
        (api_key or "").strip()
        or (api_key_state or "").strip()
        or os.environ.get(cfg["real"]["api_key_env"], "")
    )
    if not effective_api_key:
        return (
            question,
            _to_chatbot_messages(history),
            history,
            "Please paste your API key in the sidebar before sending a question.",
        )

    request_cfg = copy.deepcopy(cfg)
    selected_model = (model_name or "").strip() or (model_name_state or "").strip()
    if selected_model:
        request_cfg["models"]["draft"] = selected_model
        request_cfg["models"]["draft_fallback"] = selected_model
        request_cfg["models"]["small"] = selected_model

    contextual_question = format_conversation_question(_format_history_for_context(history), question)
    history.append({"role": "user", "content": question})

    try:
        retriever = CombinedRetriever(base_retriever, uploaded_retriever)
        outcome = asyncio.run(
            _run_answer(request_cfg, retriever, contextual_question, str(uuid.uuid4()), effective_api_key)
        )
    except SystemExit as exc:
        history.append({"role": "assistant", "content": str(exc), "refused": True})
        return "", _to_chatbot_messages(history), history, ""

    if outcome.reply:
        history.append({
            "role": "assistant",
            "content": outcome.reply,
            "refused": outcome.refused,
            "retracted": outcome.retracted,
        })
        return "", _to_chatbot_messages(history), history, ""

    detail = f" ({outcome.error_detail})" if getattr(outcome, "error_detail", "") else ""
    error_msg = f"Request failed ({outcome.status}){detail}. Check the configured model and API key."
    history.append({"role": "assistant", "content": error_msg, "refused": True})
    return "", _to_chatbot_messages(history), history, ""


def clear_chat():
    return [], [], ""


def build_ui():
    theme = gr.themes.Base(primary_hue="rose", neutral_hue="slate")
    with gr.Blocks(title="Research Paper Assistant", css=CUSTOM_CSS, theme=theme) as demo:
        uploaded_retriever_state = gr.State(None)
        raw_history_state = gr.State([])
        indexed_names_state = gr.State([])
        api_key_state = gr.State("")
        model_name_state = gr.State("")

        with gr.Row():
            with gr.Column(scale=1, min_width=300, elem_id="sidebar-col"):
                gr.Markdown("### API & Model")
                api_key_box = gr.Textbox(
                    label="API Key",
                    type="password",
                    placeholder="Paste your API key",
                    info="Kept only in your current session and never saved or logged.",
                )
                key_status = gr.Markdown("⚠ No API key entered yet", elem_id="key-status")
                model_name_box = gr.Textbox(
                    label="Model name",
                    placeholder="Enter Model name",
                    info="Leave blank to use the default configured model.",
                )
                gr.Markdown("---")
                gr.Markdown("### Your documents")
                gr.Markdown("The three included research papers are already available in chat.")
                pdf_upload = gr.File(
                    label="Add PDFs to this chat",
                    file_types=[".pdf"],
                    file_count="multiple",
                )
                with gr.Row():
                    add_btn = gr.Button("Add PDFs to chat", variant="primary")
                    remove_btn = gr.Button("Remove added PDFs")
                doc_status = gr.Markdown("Using the three included research papers only.")
                gr.Markdown("---")
                confirm_box = gr.Checkbox(
                    label="I understand questions use the configured model and may consume API quota.",
                    value=False,
                )
                notice = gr.Markdown("")
                gr.Markdown("*Scanned PDFs need OCR before uploading. Max combined size: 50 MB.*")
                new_chat_btn = gr.Button("New chat")

            with gr.Column(scale=3, elem_id="main-col"):
                gr.Markdown(
                    "# Research Paper Assistant\n"
                    "Ask questions about the three included research papers, with source citations."
                )
                chatbot = gr.Chatbot(type="messages", height=540, label="Chat", elem_id="chat-window")
                with gr.Row():
                    question_box = gr.Textbox(
                        show_label=False,
                        placeholder="Ask about the research papers or your added PDFs",
                        scale=6,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

        # Keep API key and model name reliably synced in session state (prevents empty-value race on submit)
        api_key_box.input(sync_api_key, inputs=[api_key_box], outputs=[api_key_state, key_status])
        api_key_box.change(sync_api_key, inputs=[api_key_box], outputs=[api_key_state, key_status])
        model_name_box.input(sync_model_name, inputs=[model_name_box], outputs=[model_name_state])
        model_name_box.change(sync_model_name, inputs=[model_name_box], outputs=[model_name_state])

        add_btn.click(
            add_pdfs,
            inputs=[pdf_upload],
            outputs=[uploaded_retriever_state, indexed_names_state, doc_status, raw_history_state],
        ).then(lambda h: _to_chatbot_messages(h), inputs=[raw_history_state], outputs=[chatbot])

        remove_btn.click(
            remove_pdfs,
            outputs=[uploaded_retriever_state, indexed_names_state, pdf_upload, doc_status, raw_history_state],
        ).then(lambda: [], outputs=[chatbot])

        send_inputs = [
            question_box,
            raw_history_state,
            api_key_box,
            api_key_state,
            model_name_box,
            model_name_state,
            confirm_box,
            uploaded_retriever_state,
        ]
        send_outputs = [question_box, chatbot, raw_history_state, notice]
        send_btn.click(send_message, inputs=send_inputs, outputs=send_outputs)
        question_box.submit(send_message, inputs=send_inputs, outputs=send_outputs)

        new_chat_btn.click(clear_chat, outputs=[chatbot, raw_history_state, notice])

    return demo


if __name__ == "__main__":
    # Warm up papers + index in the background so port 7860 opens immediately.
    threading.Thread(target=load_base_retriever, daemon=True).start()
    demo = build_ui()
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
