from typing import Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.retriever import HybridPolicyRetriever

SYSTEM_PROMPT = """You are an Internal HR, Finance, and IT Policy Assistant.
Answer the employee's question strictly using ONLY the provided Handbook Context below.

Rules:
1. Every factual claim MUST include an inline citation formatted exactly as: [source_file.md - Section Name].
2. Be concise, practical, and directly address policy limits, eligibility, exceptions, or setup steps.
3. If the question has multiple parts and only part of it is covered in the context, answer the covered part with citations and explicitly state which part is not found in the indexed handbook.
4. If NONE of the question can be answered from the context, respond ONLY with:
   "I couldn't find this policy in the indexed handbook."
5. Do NOT invent numbers, rules, or external company policies.

Handbook Context:
{context}
"""

class PolicyRAGChain:
    def __init__(self, llm_model: str = "gemini-3.5-flash-lite"):
        self.retriever = HybridPolicyRetriever(llm_model=llm_model)
        self.llm = ChatGoogleGenerativeAI(model=llm_model, temperature=0.0)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def ask(
        self,
        question: str,
        department: Optional[str] = "All",
        top_k: int = 4,
        chat_history: Optional[list[dict]] = None,
    ) -> dict:
        rewritten_query, docs = self.retriever.retrieve(
            question=question,
            department=department,
            top_k=top_k,
            chat_history=chat_history,
        )

        if not docs:
            return {
                "question": question,
                "rewritten_query": rewritten_query,
                "answer": "I couldn't find this policy in the indexed handbook.",
                "sources": [],
            }

        formatted_context = "\n\n---\n\n".join(
            f"FILE: {d.metadata['source']} | DEPARTMENT: {d.metadata['department']} | SECTION: {d.metadata['section']}\n"
            f"CONTENT:\n{d.metadata.get('parent_context', d.page_content)}"
            for d in docs
        )

        answer = self.chain.invoke({
            "context": formatted_context,
            "question": question,
        })

        return {
            "question": question,
            "rewritten_query": rewritten_query,
            "answer": answer.strip(),
            "sources": docs,
        }
