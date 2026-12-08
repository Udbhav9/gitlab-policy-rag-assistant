import os
import json
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import Faithfulness, ResponseRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from src.ingest import build_vector_store
from src.chain import PolicyRAGChain

def run_benchmark():
    if not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError("Set GOOGLE_API_KEY in your environment before running eval.")

    build_vector_store(force_rebuild=False)
    rag = PolicyRAGChain(llm_model="gemini-2.5-flash")

    with open("eval/test_qa.json", "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    raw_hits, rewritten_hits, in_scope_total = 0, 0, 0
    refusal_passed, out_of_scope_total = 0, 0

    ragas_records = {
        "user_input": [],
        "response": [],
        "retrieved_contexts": [],
        "reference": [],
    }

    for item in test_cases:
        q = item["question"]
        expected = item["expected_source"]

        if expected == "OUT_OF_SCOPE":
            out_of_scope_total += 1
            res = rag.ask(q)
            if "couldn't find this policy" in res["answer"].lower():
                refusal_passed += 1
            continue

        in_scope_total += 1
        _, raw_docs = rag.retriever.retrieve(q, use_rewrite=False, top_k=4)
        _, rew_docs = rag.retriever.retrieve(q, use_rewrite=True, top_k=4)

        if expected in [d.metadata["source"] for d in raw_docs]:
            raw_hits += 1
        if expected in [d.metadata["source"] for d in rew_docs]:
            rewritten_hits += 1

        res = rag.ask(q)
        ragas_records["user_input"].append(q)
        ragas_records["response"].append(res["answer"])
        ragas_records["retrieved_contexts"].append([d.page_content for d in res["sources"]])
        ragas_records["reference"].append(item["ground_truth"])

    print(f"Hit Rate @ 4 (Raw Query)       : {raw_hits}/{in_scope_total}")
    print(f"Hit Rate @ 4 (Rewritten Query) : {rewritten_hits}/{in_scope_total}")
    print(f"Out-of-Scope Refusal Accuracy  : {refusal_passed}/{out_of_scope_total}")

    evaluator_llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0))
    evaluator_emb = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))

    eval_dataset = Dataset.from_dict(ragas_records)
    ragas_result = evaluate(
        dataset=eval_dataset,
        metrics=[Faithfulness(), ResponseRelevancy()],
        llm=evaluator_llm,
        embeddings=evaluator_emb,
    )
    print("\nRAGAS Scores:")
    print(ragas_result)

if __name__ == "__main__":
    run_benchmark()
