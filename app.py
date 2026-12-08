# Streamlit Cloud SQLite3 compatibility shim for ChromaDB
__import__("pysqlite3")
import sys
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

import os
import streamlit as st
from src.ingest import build_vector_store
from src.chain import PolicyRAGChain

st.set_page_config(page_title="Internal HR & IT Policy Assistant", page_icon="📘", layout="wide")

# Load API key from Streamlit Secrets or Environment
if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

if not os.environ.get("GOOGLE_API_KEY"):
    st.error("Missing `GOOGLE_API_KEY`. Add it in Streamlit App Settings → Secrets.")
    st.stop()

@st.cache_resource
def initialize_rag():
    with st.spinner("Indexing GitLab Handbook policies (first boot only)..."):
        build_vector_store(force_rebuild=False)
    return PolicyRAGChain(llm_model="gemini-3.5-flash-lite")

st.title("📘 Internal HR, Leave & IT Helpdesk Assistant")
st.caption("Hybrid RAG (ChromaDB + BM25 + Query Rewriting) over the GitLab Handbook")

with st.sidebar:
    st.header("🔍 Search Filters")
    department = st.selectbox(
        "Filter by Department",
        options=["All", "HR & Leave", "Expenses", "IT & Security", "Onboarding"],
        index=0,
    )
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=2, max_value=6, value=4)

    st.divider()
    st.subheader("💡 Try a Sample Question")
    samples = [
        "Can I expense a monitor for my home office?",
        "How does PTO work and is there a day limit?",
        "What password manager do we use for work?",
        "How do I request access to a new software tool?",
        "What is Apple's parental leave policy?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["prefill_question"] = s

rag = initialize_rag()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("rewritten"):
            st.caption(f"🔄 **Rewritten Search Query:** `{msg['rewritten']}`")
        if msg.get("sources"):
            with st.expander("📄 View Retrieved Handbook Sources"):
                for idx, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**{idx}. `{src.metadata['source']}`** — *{src.metadata['section']}* "
                        f"(Dept: `{src.metadata['department']}`, RRF Score: `{src.metadata.get('rrf_score', 'N/A')}`)"
                    )
                    st.code(src.page_content, language="markdown")

prompt_input = st.chat_input("Ask about PTO, expense limits, 1Password, or onboarding...")
if "prefill_question" in st.session_state:
    prompt_input = st.session_state.pop("prefill_question")

if prompt_input:
    st.session_state.messages.append({"role": "user", "content": prompt_input})
    with st.chat_message("user"):
        st.markdown(prompt_input)

    with st.chat_message("assistant"):
        with st.spinner("Rewriting query & searching handbook..."):
            result = rag.ask(question=prompt_input, department=department, top_k=top_k)

        st.markdown(result["answer"])
        st.caption(f"🔄 **Rewritten Search Query:** `{result['rewritten_query']}`")

        if result["sources"]:
            with st.expander("📄 View Retrieved Handbook Sources"):
                for idx, src in enumerate(result["sources"], 1):
                    st.markdown(
                        f"**{idx}. `{src.metadata['source']}`** — *{src.metadata['section']}* "
                        f"(Dept: `{src.metadata['department']}`, RRF Score: `{src.metadata.get('rrf_score', 'N/A')}`)"
                    )
                    st.code(src.page_content, language="markdown")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "rewritten": result["rewritten_query"],
        "sources": result["sources"],
    })
