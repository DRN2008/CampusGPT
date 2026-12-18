import os

import streamlit as st

import rag

st.set_page_config(page_title="CampusGPT", page_icon="🎓", layout="wide")

QUOTA_MSG = (
    "⚠️ The shared Gemini free quota is used up right now. "
    "Please try again in a few minutes, or paste your own free Gemini API key "
    "in the sidebar (🔑 section)."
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
    "messages": [],       # chat history: {"role", "content", "sources", "searched"}
    "sections": None,     # list of section dicts
    "router": None,       # local keyword router
    "cache": {},          # section id -> (faiss index, chunks), built lazily
    "files_key": None,    # remembers which files were loaded
    "topic_map": None,
    "questions": None,
}
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

# ---------- sidebar ----------
with st.sidebar:
    st.title("🎓 CampusGPT")
    st.caption("Ask questions from your own PDFs, even big ones.")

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
    n_sections = st.slider("Sections to search (auto mode)", 1, 4, 2,
                           help="More sections = wider search but slower and uses more quota.")
    min_score = st.slider("Relevance threshold", 0.0, 0.9, 0.45, 0.05,
                          help="Chunks scoring below this are ignored.")

# ---------- pick which key to use ----------
api_key = user_key.strip() if user_key else server_key
if not api_key:
    st.error("No API key found. Add GOOGLE_API_KEY to .env / Streamlit secrets, or paste your own key in the sidebar.")
    st.stop()
rag.configure(api_key)

# ---------- load PDFs and split into sections (no API calls, so it is fast) ----------
if uploaded:
    files_key = tuple((f.name, f.size) for f in uploaded)
    if files_key != st.session_state.files_key:
        with st.spinner("Reading PDFs and finding sections..."):
            sections = []
            for f in uploaded:
                pages, outline = rag.load_pdf(f, name=f.name)
                sections.extend(rag.build_sections(pages, outline))
            rag.number_sections(sections)

        if not sections:
            st.error("No text found. These PDFs may be scanned images.")
            st.stop()

        st.session_state.sections = sections
        st.session_state.router = rag.build_router(sections)
        st.session_state.cache = {}
        st.session_state.files_key = files_key
        st.session_state.messages = []
        st.session_state.topic_map = None
        st.session_state.questions = None
        st.sidebar.success(f"Found {len(sections)} sections. Ready to chat!")

# ---------- main area ----------
st.header("Chat with your documents")

sections = st.session_state.sections
if not sections:
    st.info("👈 Upload one or more PDFs in the sidebar to get started.")
    st.stop()

# Sidebar controls that need the sections
with st.sidebar:
    scope_ids = st.multiselect(
        "Focus on specific section(s) (optional)",
        options=[s["id"] for s in sections],
        format_func=lambda i: rag.section_label(sections[i]),
        help="Leave empty and CampusGPT will pick the best sections automatically.",
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.messages:
        transcript = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages
        )
        st.download_button("Download chat", transcript, file_name="campusgpt_chat.txt")

# Document map: read the subtopics first
with st.expander(f"🗺️ Document map ({len(sections)} sections)"):
    st.caption("Skim the structure first, then ask about the part you want to go deep into.")
    for s in sections:
        st.markdown(f"- **{s['title']}** · {s['source']} · pages {s['start']}-{s['end']}")
    if st.button("✨ Generate topic summary of each section"):
        with st.spinner("Reading section openings..."):
            try:
                st.session_state.topic_map = rag.generate_topic_map(sections)
            except rag.QuotaError:
                st.error(QUOTA_MSG)
    if st.session_state.topic_map:
        st.markdown(st.session_state.topic_map)

# Practice questions feature
with st.expander("📝 Generate practice questions"):
    if st.button("Create 5 questions"):
        with st.spinner("Writing questions..."):
            try:
                st.session_state.questions = rag.generate_practice_questions(sections)
            except rag.QuotaError:
                st.error(QUOTA_MSG)
    if st.session_state.questions:
        st.markdown(st.session_state.questions)


def show_sources(sources, searched):
    if searched:
        st.caption("Searched sections: " + " | ".join(searched))
    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.markdown(
                    f"**{s['source']}**, page {s['page']} · {s.get('section', '')} "
                    f"(similarity {s['score']:.2f})"
                )
                st.caption(s["text"][:300] + "...")


# Show earlier messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources"), m.get("searched"))

# New question
question = st.chat_input("Ask a question about your PDF...")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    with st.chat_message("assistant"):
        with st.spinner("Finding the right sections and reading them in detail..."):
            try:
                answer, sources, searched = rag.ask(
                    question,
                    sections,
                    st.session_state.router,
                    st.session_state.cache,
                    scope_ids=scope_ids,
                    chat_history=history,
                    top_k=top_k,
                    min_score=min_score,
                    mode=mode,
                    n_sections=n_sections,
                )
            except rag.QuotaError:
                answer, sources, searched = QUOTA_MSG, [], []
        st.markdown(answer)
        show_sources(sources, searched)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "searched": searched}
    )
