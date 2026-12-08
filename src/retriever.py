import pickle
from typing import Optional
from flashrank import Ranker, RerankRequest
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

CHROMA_DIR = "chroma_db"
BM25_CORPUS_PATH = "chroma_db/bm25_docs.pkl"

class HybridPolicyRetriever:
    def __init__(self, llm_model: str = "gemini-3.5-flash-lite", embed_model: str = "all-MiniLM-L6-v2"):
        self.llm = ChatGoogleGenerativeAI(model=llm_model, temperature=0.0)
        self.embeddings = HuggingFaceEmbeddings(model_name=embed_model)
        self.vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
            collection_name="gitlab_handbook",
        )
        with open(BM25_CORPUS_PATH, "rb") as f:
            self.all_docs: list[Document] = pickle.load(f)

        # Lightweight CPU Cross-Encoder Reranker (~34MB)
        self.reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="/tmp/flashrank")

        self.rewrite_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a search query optimizer for an internal HR, Finance, and IT company handbook. "
                "Using the Recent Chat History (if any) to resolve pronouns or follow-up references, "
                "rewrite the employee's latest question into 1 to 3 standalone, keyword-rich search queries "
                "(each max 12 words) using formal policy terminology. "
                "Output ONLY one query per line—no numbering, bullets, or explanations."
            ),
            ("human", "Recent Chat History:\n{history}\n\nLatest Employee Question: {question}"),
        ])
        self.rewriter_chain = self.rewrite_prompt | self.llm | StrOutputParser()

    def expand_queries(self, question: str, chat_history: Optional[list[dict]] = None) -> list[str]:
        history_text = "None"
        if chat_history:
            recent = chat_history[-4:]  # Last 2 user-assistant exchanges
            history_text = "\n".join(f"{m['role'].upper()}: {m['content'][:250]}" for m in recent)

        raw = self.rewriter_chain.invoke({"history": history_text, "question": question}).strip()
        queries = [
            q.strip().strip('"').strip("'").lstrip("-•0123456789. ")
            for q in raw.splitlines()
            if q.strip()
        ]
        return queries[:3] if queries else [question]

    def _reciprocal_rank_fusion(
        self, ranked_lists: list[list[Document]], k: int = 60, candidate_limit: int = 12
    ) -> list[Document]:
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for doc_list in ranked_lists:
            for rank, doc in enumerate(doc_list):
                key = f"{doc.metadata.get('source')}::{doc.page_content[:120]}"
                doc_map[key] = doc
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

        ranked_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        candidates = []
        for key in ranked_keys[:candidate_limit]:
            doc = doc_map[key]
            doc.metadata["rrf_score"] = round(scores[key], 4)
            candidates.append(doc)
        return candidates

    def _rerank(self, query: str, candidates: list[Document], top_n: int) -> list[Document]:
        if not candidates:
            return []

        passages = [
            {"id": idx, "text": doc.page_content}
            for idx, doc in enumerate(candidates)
        ]
        rerank_req = RerankRequest(query=query, passages=passages)
        results = self.reranker.rerank(rerank_req)

        reranked_docs: list[Document] = []
        seen_sections: set[str] = set()

        for res in results:
            doc = candidates[res["id"]]
            doc.metadata["rerank_score"] = round(float(res["score"]), 4)
            # Deduplicate identical parent sections so top_k gives diverse sections
            sec_key = f"{doc.metadata.get('source')}::{doc.metadata.get('section')}"
            if sec_key not in seen_sections:
                seen_sections.add(sec_key)
                reranked_docs.append(doc)
            if len(reranked_docs) >= top_n:
                break

        return reranked_docs

    def retrieve(
        self,
        question: str,
        department: Optional[str] = None,
        top_k: int = 4,
        use_rewrite: bool = True,
        chat_history: Optional[list[dict]] = None,
    ) -> tuple[str, list[Document]]:
        queries = self.expand_queries(question, chat_history) if use_rewrite else [question]

        search_kwargs = {"k": 8}
        if department and department != "All":
            search_kwargs["filter"] = {"department": department}

        filtered_corpus = (
            [d for d in self.all_docs if d.metadata.get("department") == department]
            if department and department != "All"
            else self.all_docs
        )
        bm25 = BM25Retriever.from_documents(filtered_corpus) if filtered_corpus else None
        if bm25:
            bm25.k = 8

        ranked_lists: list[list[Document]] = []
        for q in queries:
            ranked_lists.append(self.vectorstore.similarity_search(q, **search_kwargs))
            if bm25:
                ranked_lists.append(bm25.invoke(q))

        candidates = self._reciprocal_rank_fusion(ranked_lists, candidate_limit=12)
        rerank_query = queries[0] if len(queries) == 1 else f"{question} ({'; '.join(queries)})"
        final_docs = self._rerank(rerank_query, candidates, top_n=top_k)
        return " | ".join(queries), final_docs
