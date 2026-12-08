# Streamlit Cloud SQLite3 compatibility shim for ChromaDB
__import__("pysqlite3")
import sys
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

import os
import streamlit as st
from src.ingest import build_vector_store
from src.chain import PolicyRAGChain

st.set_page_config(page_title="Internal HR & IT Policy Assistant", page_icon="📘", layout="wide")

if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

if not os.environ.get("GOOGLE_API_KEY"):
    st.error("Missing `GOOGLE_API_KEY`. Add it in Streamlit App Settings → Secrets.")
    st.stop()

@st.cache_resource
def initialize_rag(force_rebuild: bool = False):
    with st.spinner("Indexing GitLab Handbook policies & loading Cross-Encoder reranker..."):
        build_vector_store(force_rebuild=force_rebuild)
    return PolicyRAGChain(llm_model="gemini-3.5-flash-lite")

st.title("📘 Internal HR, Leave & IT Helpdesk Assistant")
st.caption("Multi-Query Hybrid RAG (ChromaDB + BM25 + RRF + FlashRank Cross-Encoder) over the GitLab Handbook")

rag = initialize_rag(force_rebuild=False)

with st.sidebar:
    st.header("🔍 Search Filters")
    department = st.selectbox(
        "Filter by Department",
        options=["All", "HR & Leave", "Expenses", "IT & Security", "Onboarding"],
        index=0,
    )
    top_k = st.slider("Retrieved Sections (Top-K)", min_value=2, max_value=6, value=4)

    st.divider()
    st.subheader("💡 Try a Sample Question")
    samples = [
        "Can I expense a monitor for my home office?",
        "If I take more than 25 consecutive days of PTO, do I need special approval?",
        "What are the rules for using 1Password and 2FA?",
        "How do I submit an AR to get access to a new tool?",
        "What is Apple's parental leave policy?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["prefill_question"] = s

    st.divider()
    st.subheader("📊 Knowledge Base Stats")
    total_words = sum(len(d.page_content.split()) for d in rag.retriever.all_docs)
    unique_files = len({d.metadata["source"] for d in rag.retriever.all_docs})
    st.caption(f"Indexed **{unique_files} policy docs** • **{len(rag.retriever.all_docs)} chunks** • **~{total_words:,} words**")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("🔄 Re-Index", use_container_width=True):
            st.cache_resource.clear()
            rag = initialize_rag(force_rebuild=True)
            st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("rewritten"):
            st.caption(f"🔄 **Expanded Search Queries:** `{msg['rewritten']}`")
        if msg.get("sources"):
            with st.expander("📄 View Reranked Handbook Sources"):
                for idx, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**{idx}. `{src.metadata['source']}`** — *{src.metadata['section']}* "
                        f"(Dept: `{src.metadata['department']}` | Rerank: `{src.metadata.get('rerank_score', 'N/A')}` | RRF: `{src.metadata.get('rrf_score', 'N/A')}`)"
                    )
                    st.code(src.metadata.get("parent_context", src.page_content), language="markdown")

prompt_input = st.chat_input("Ask about PTO, expense limits, 1Password, or follow up on a previous answer...")
if "prefill_question" in st.session_state:
    prompt_input = st.session_state.pop("prefill_question")

if prompt_input:
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt_input})
    with st.chat_message("user"):
        st.markdown(prompt_input)

    with st.chat_message("assistant"):
        with st.spinner("Expanding queries, hybrid searching & cross-encoder reranking..."):
            result = rag.ask(
                question=prompt_input,
                department=department,
                top_k=top_k,
                chat_history=prior_history,
            )

        st.markdown(result["answer"])
        st.caption(f"🔄 **Expanded Search Queries:** `{result['rewritten_query']}`")

        if result["sources"]:
            with st.expander("📄 View Reranked Handbook Sources"):
                for idx, src in enumerate(result["sources"], 1):
                    st.markdown(
                        f"**{idx}. `{src.metadata['source']}`** — *{src.metadata['section']}* "
                        f"(Dept: `{src.metadata['department']}` | Rerank: `{src.metadata.get('rerank_score', 'N/A')}` | RRF: `{src.metadata.get('rrf_score', 'N/A')}`)"
                    )
                    st.code(src.metadata.get("parent_context", src.page_content), language="markdown")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "rewritten": result["rewritten_query"],
        "sources": result["sources"],
    })
