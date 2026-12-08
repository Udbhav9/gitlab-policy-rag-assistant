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
    with st.spinner("Fetching GitLab Handbook policies & building Hybrid Index..."):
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
        "What is the Paid Time Off (PTO) and leave policy?",
        "How many weeks of paid parental leave do I get?",
        "Can I expense a monitor for my home office?",
        "What are the rules for using 1Password and 2FA?",
        "What is Apple's parental leave policy?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["prefill_question"] = s

    st.divider()
    st.subheader("📊 Knowledge Base Stats")
    total_words = sum(len(d.page_content.split()) for d in rag.retriever.all_docs)
    dept_files: dict[str, set[str]] = {}
    for d in rag.retriever.all_docs:
        dept_files.setdefault(d.metadata["department"], set()).add(d.metadata["source"])
    unique_files = sum(len(v) for v in dept_files.values())
    st.caption(f"Indexed **{unique_files} policy docs** • **{len(rag.retriever.all_docs)} chunks** • **~{total_words:,} words**")

    with st.expander("📂 View Indexed Policy Files"):
        for dept_name, files in sorted(dept_files.items()):
            st.markdown(f"**{dept_name}**")
            for fname in sorted(files):
                st.caption(f"• `{fname}`")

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

prompt_input = st.chat_input("Ask about PTO, parental leave, expense limits, 1Password, or onboarding...")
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
