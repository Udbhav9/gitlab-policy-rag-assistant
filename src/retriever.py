import pickle
from typing import Optional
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

        self.rewrite_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a search query optimizer for an internal HR, Finance, and IT company handbook. "
                "Rewrite the employee's question into a concise, keyword-rich search query (max 15 words) "
                "using formal policy terminology. Output ONLY the rewritten query—no explanations."
            ),
            ("human", "{question}"),
        ])
        self.rewriter_chain = self.rewrite_prompt | self.llm | StrOutputParser()

    def rewrite_query(self, question: str) -> str:
        rewritten = self.rewriter_chain.invoke({"question": question}).strip()
        return rewritten.strip('"').strip("'")

    def _reciprocal_rank_fusion(
        self, vector_docs: list[Document], bm25_docs: list[Document], k: int = 60, top_n: int = 4
    ) -> list[Document]:
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(vector_docs):
            key = f"{doc.metadata.get('source')}::{doc.page_content[:120]}"
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

        for rank, doc in enumerate(bm25_docs):
            key = f"{doc.metadata.get('source')}::{doc.page_content[:120]}"
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)

        ranked_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        fused_docs = []
        for key in ranked_keys[:top_n]:
            doc = doc_map[key]
            doc.metadata["rrf_score"] = round(scores[key], 4)
            fused_docs.append(doc)
        return fused_docs

    def retrieve(
        self, question: str, department: Optional[str] = None, top_k: int = 4, use_rewrite: bool = True
    ) -> tuple[str, list[Document]]:
        search_query = self.rewrite_query(question) if use_rewrite else question

        search_kwargs = {"k": top_k * 2}
        if department and department != "All":
            search_kwargs["filter"] = {"department": department}

        vector_docs = self.vectorstore.similarity_search(search_query, **search_kwargs)

        filtered_corpus = (
            [d for d in self.all_docs if d.metadata.get("department") == department]
            if department and department != "All"
            else self.all_docs
        )

        if filtered_corpus:
            bm25 = BM25Retriever.from_documents(filtered_corpus)
            bm25.k = top_k * 2
            bm25_docs = bm25.invoke(search_query)
        else:
            bm25_docs = []

        final_docs = self._reciprocal_rank_fusion(vector_docs, bm25_docs, top_n=top_k)
        return search_query, final_docs
