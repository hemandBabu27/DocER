import streamlit as st

from src.config import CHUNKS_PATH, META_PATH, SOURCE_PATH
from src.ingest import build_index
from src.rag_engine import ERDocsRAG

st.set_page_config(
    page_title="ER Docs",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    #MainMenu, footer, header {visibility: hidden;}
    [data-testid="stSidebar"] {display: none;}
    .block-container {max-width: 820px; padding-top: 2.5rem; padding-bottom: 7rem;}
    .er-head {text-align:center; padding: 1.5rem 0 1rem;}
    .er-logo {font-size: 2rem; font-weight: 800; letter-spacing: -1px;}
    .er-sub {color: var(--text-color); opacity:.68; font-size:.95rem; margin-top:.35rem;}
    [data-testid="stChatMessage"] {border: 1px solid rgba(128,128,128,.15); border-radius: 16px; padding: 1rem;}
    [data-testid="stChatInput"] {border-radius: 16px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Opening ER Docs...")
def load_rag(index_stamp: float) -> ERDocsRAG:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Missing syllabus source: {SOURCE_PATH}")
    if not META_PATH.exists() or not CHUNKS_PATH.exists() or SOURCE_PATH.stat().st_mtime > META_PATH.stat().st_mtime:
        build_index()
    return ERDocsRAG()


def get_gemini_api_key():
    """Read an optional Gemini key from environment or Streamlit secrets."""
    import os

    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        return None


def source_labels(results):
    labels = []
    seen = set()
    for item in results:
        chunk = item.chunk
        course = chunk.get("course_code", "")
        page = chunk.get("page")
        label = "{} · Page {}".format(chunk["source_file"], page) if page is not None else chunk["source_file"]
        if course:
            label += f" · {course}"
        if label not in seen:
            labels.append(label)
            seen.add(label)
    return labels


def main():
    st.markdown(
        """
        <div class="er-head">
            <div class="er-logo">⚡ ER Docs</div>
            <div class="er-sub">TKMCE · Electrical &amp; Computer Engineering · 2024 Scheme</div>
            <div class="er-sub">Ask a question. Get a clear answer from syllabus.md.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        stamp = SOURCE_PATH.stat().st_mtime if SOURCE_PATH.exists() else 0.0
        rag = load_rag(stamp)
    except Exception as exc:
        st.error(f"Could not load the ER Docs index: {exc}")
        if st.button("Build index"):
            with st.spinner("Building the document index..."):
                build_index()
                st.cache_resource.clear()
                st.rerun()
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! Ask me about ER courses, credits, marks, modules, textbooks, "
                    "electives or academic regulations. I answer only from syllabus.md "
                    "and include page references."
                ),
                "sources": [],
            }
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.caption("Sources: " + "  ·  ".join(message["sources"]))

    prompt = st.chat_input("Enter your question…")
    if prompt and prompt.strip():
        st.session_state.messages.append(
            {"role": "user", "content": prompt.strip(), "sources": []}
        )
        with st.chat_message("user"):
            st.markdown(prompt.strip())

        with st.chat_message("assistant"):
            with st.spinner("Finding the answer..."):
                api_key = get_gemini_api_key()
                response = rag.answer_question(
                    query=prompt.strip(),
                    mode="gemini" if api_key else "offline",
                    api_key=api_key,
                    model_name="gemini-2.5-flash",
                    semester_filter=None,
                    course_filter=None,
                    history=st.session_state.messages[:-1],
                    top_k=10,
                )
            answer = response.get("answer", "I could not find an answer in the syllabus.md.")
            st.markdown(answer)
            sources = source_labels(response.get("results", []))
            if sources:
                st.caption("Sources: " + "  ·  ".join(sources))

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


if __name__ == "__main__":
    main()
