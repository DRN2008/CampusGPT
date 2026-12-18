import os

import streamlit as st

import rag

st.set_page_config(page_title="CampusGPT", page_icon="🎓", layout="wide")

QUOTA_MSG = (
    "⚠️ The shared Gemini free quota is used up right now. "
    "Please try again in a few minutes, use a smaller PDF, "
    "or paste your own free Gemini API key in the sidebar (🔑 section)."
)

# ---------- server API key (local .env or Streamlit Cloud secrets) ----------
server_key = os.getenv("GOOGLE_API_KEY")
if not server_key:
    try:
        server_key = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        server_key = None

# ---------- session state ----------
defaults = {
    "messages": [],       # chat history: {"role", "content", "sources"}
    "index": None,
    "chunks": None,
    "files_key": None,    # remembers which files were indexed
    "questions": None,
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

# ---------- sidebar ----------
with st.sidebar:
    st.title("🎓 CampusGPT")
    st.caption("Ask questions from your own PDFs.")

    uploaded = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)

    with st.expander("🔑 Use your own Gemini API key (optional)"):
        user_key = st.text_input("Your API key", type="password")
        st.caption(
            "Get a free key at aistudio.google.com/apikey. "
            "It is used only in your session and never stored. "
            "Using your own key avoids shared-quota errors."
        )

    st.subheader("Settings")
    mode = st.selectbox("Answer style", list(rag.MODES.keys()))
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, 4)
    min_score = st.slider("Relevance threshold", 0.0, 0.9, 0.45, 0.05,
                          help="Chunks scoring below this are ignored.")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:
        transcript = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages
        )
        st.download_button("Download chat", transcript, file_name="campusgpt_chat.txt")

# ---------- pick which key to use ----------
api_key = user_key.strip() if user_key else server_key
if not api_key:
    st.error("No API key found. Add GOOGLE_API_KEY to .env / Streamlit secrets, or paste your own key in the sidebar.")
    st.stop()
rag.configure(api_key)

# ---------- build the index when files change ----------
if uploaded:
    files_key = tuple((f.name, f.size) for f in uploaded)
    if files_key != st.session_state.files_key:
        with st.spinner("Reading PDFs..."):
            pages = []
            for f in uploaded:
                pages.extend(rag.load_pdf(f, name=f.name))

        if not pages:
            st.error("No text found. These PDFs may be scanned images.")
            st.stop()

        chunks = rag.chunk_pages(pages)

        if len(chunks) > rag.MAX_CHUNKS:
            st.error(
                f"This document is too large for the free demo ({len(chunks)} chunks, "
                f"limit {rag.MAX_CHUNKS}). Please upload a smaller PDF, such as a few "
                f"chapters or about 30-40 pages."
            )
            st.stop()

        bar = st.progress(0.0, text="Building search index... this can take a minute.")
        try:
            index = rag.build_vector_index(
                chunks, progress=lambda p: bar.progress(p, text="Building search index...")
            )
        except rag.QuotaError:
            bar.empty()
            st.error(QUOTA_MSG)
            st.stop()
        except Exception as e:
            bar.empty()
            st.error(f"Could not build the index: {e}")
            st.stop()
        bar.empty()

        st.session_state.index = index
        st.session_state.chunks = chunks
        st.session_state.files_key = files_key
        st.session_state.messages = []
        st.session_state.questions = None
        st.sidebar.success(f"Indexed {len(pages)} pages into {len(chunks)} chunks.")

# ---------- main area ----------
st.header("Chat with your documents")

if st.session_state.index is None:
    st.info("👈 Upload one or more PDFs in the sidebar to get started.")
    st.stop()

# Practice questions feature
with st.expander("📝 Generate practice questions"):
    if st.button("Create 5 questions"):
        with st.spinner("Writing questions..."):
            try:
                st.session_state.questions = rag.generate_practice_questions(st.session_state.chunks)
            except rag.QuotaError:
                st.error(QUOTA_MSG)
    if st.session_state.questions:
        st.markdown(st.session_state.questions)

# Show earlier messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']:.2f})")
                    st.caption(s["text"][:300] + "...")

# New question
question = st.chat_input("Ask a question about your PDF...")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, sources = rag.ask(
                    question,
                    st.session_state.index,
                    st.session_state.chunks,
                    chat_history=history,
                    top_k=top_k,
                    min_score=min_score,
                    mode=mode,
                )
            except rag.QuotaError:
                answer, sources = QUOTA_MSG, []
        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['source']}**, page {s['page']} (similarity {s['score']:.2f})")
                    st.caption(s["text"][:300] + "...")

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
