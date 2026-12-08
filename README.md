# gitlab-policy-rag-assistant

```markdown
# 📘 Internal HR, Leave & IT Policy RAG Assistant

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-Hybrid_RAG-green.svg)
![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-orange.svg)
![FlashRank](https://img.shields.io/badge/Reranker-FlashRank_CrossEncoder-purple.svg)

An end-to-end **Multi-Query Hybrid Retrieval-Augmented Generation (RAG)** helpdesk assistant built over the public **GitLab Company Handbook**. Designed to eliminate repetitive HR, Finance, and IT onboarding questions by answering employee policy queries with strict inline section citations, multi-turn conversational memory, and zero-hallucination refusal guardrails.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Employee Question + Chat History] --> B[Query Rewriter & Decomposer<br/>Gemini 3.5 Flash-Lite]
    B -->|Original + 2 Policy Sub-Queries| C{Hybrid Parallel Retrieval}
    C -->|Semantic Dense Search| D[(ChromaDB<br/>all-MiniLM-L6-v2)]
    C -->|Exact Lexical Search| E[(BM25 Keyword Index<br/>Acronyms: PTO, 1Password, AR)]
    D --> F[Reciprocal Rank Fusion<br/>Top-16 Candidates]
    E --> F
    F --> G[FlashRank Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-12-v2]
    G -->|Top-K Deduplicated Parent Windows| H[Grounded Answer Generator<br/>Strict Citation & Refusal Prompt]
    H --> I[Cited Response + Expandable Raw Markdown Sources]

```

---

## ✨ Key Engineering Highlights

* **Self-Healing GitLab Handbook Ingestion (`fetch_data.py` & `src/ingest.py`):** Dynamically discovers and fetches live Markdown policy documents across 4 departments (**HR & Leave**, **Expenses**, **IT & Security**, **Onboarding**) via the GitLab Repository Tree API, strips YAML/Hugo frontmatter, and splits documents along `#`, `##`, and `###` headings.
* **Parent-Window Context Preservation:** Indexes sharp `700`-character child chunks (`120`-char overlap) for high-precision matching while attaching an `1,800`-character centered parent section window (`parent_context`) so stipend caps, tables, and multi-step rules are never cut off during generation.
* **History-Aware Multi-Query Expansion:** Resolves follow-up pronouns from recent conversation turns and decomposes compound questions into standalone policy search queries alongside the original prompt.
* **Hybrid Retrieval + Cross-Encoder Reranking (`src/retriever.py`):** Fuses **ChromaDB** semantic search (`all-MiniLM-L6-v2`) and **BM25** exact keyword search via **Reciprocal Rank Fusion (RRF)**, then re-scores top candidates jointly with a lightweight CPU **FlashRank Cross-Encoder** (`ms-marco-MiniLM-L-12-v2`).
* **Strict Grounding & Partial-Refusal Guardrails (`src/chain.py`):** Enforces inline `[file.md - Section Breadcrumb]` citations on every factual claim and explicitly separates covered rules from unindexed or out-of-scope questions.

---

## 📚 Indexed Knowledge Base

On initial boot (or via the sidebar **🔄 Re-Index** control), the pipeline indexes **12 live policy Markdown files (~440+ chunks / ~32,000+ words)** across four operational domains:

| Department | Example Indexed Policies | Sample Covered Topics |
| --- | --- | --- |
| **HR & Leave** | `paid_time_off.md`, `general_and_entity_benefits.md`, `parental_leave.md`, `relocation.md` | Flexible PTO, 25-day consecutive vacation rule, 16-week paid parental leave, relocation support |
| **Expenses** | `global_travel_and_expenses.md`, `office_equipment_supplies.md` | `$1,500 USD` new-hire home office stipend, `$500 USD` yearly refresh, travel & meal rules |
| **IT & Security** | `password_standard.md`, `acceptable_use_policy.md`, `it_handbook_and_laptops.md` | Mandatory `1Password` & `2FA` standards, laptop lifecycle, acceptable device use |
| **Onboarding** | `general_onboarding.md`, `access_requests.md` | First-week checklist, baseline entitlements vs. individual Access Requests (ARs) |

---

## 🧪 Verified System Behavior

| Test Scenario | Sample Query | Grounded Output Behavior |
| --- | --- | --- |
| **Stipend & Threshold Extraction** | *"Can I expense a monitor for my home office, and who owns the hardware?"* | Cites the `$1,500 USD` new-hire stipend and `$500 USD` yearly refresh from `[global_travel_and_expenses.md - 4. PROCEDURES > 4.1 NON-TRAVEL RELATED EXPENSES]`, while explicitly flagging that hardware ownership is not specified in the retrieved context. |
| **Policy Boundary Precision** | *"If I take more than 25 consecutive calendar days of PTO, do I need special permission?"* | Cites the 25-consecutive-calendar-day Flexible PTO rule from `[general_and_entity_benefits.md]` and avoids inventing unindexed approval workflows. |
| **Out-of-Scope Anti-Hallucination** | *"What is Apple's corporate parental leave policy?"* | Blocks pre-trained LLM world knowledge and returns: *"I couldn't find this policy in the indexed handbook."* |

---

## 📂 Repository Structure

```text
gitlab-policy-rag-assistant/
├── app.py                  # Streamlit UI with department metadata filters & source inspector
├── fetch_data.py           # Live GitLab Repository API Markdown policy fetcher
├── src/
│   ├── ingest.py           # Header-aware chunking, parent windowing & versioned ChromaDB builder
│   ├── retriever.py        # History-aware query expansion, Hybrid (Vector + BM25) RRF & FlashRank
│   └── chain.py            # Grounded Gemini prompt chain with inline citation enforcement
├── eval/
│   ├── test_qa.json        # Ground-truth evaluation dataset (in-scope + refusal traps)
│   └── run_eval.py         # Automated Hit Rate @ K & RAGAS Faithfulness / Relevancy benchmark
├── requirements.txt
└── README.md

```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone [https://github.com/Udbhav9/gitlab-policy-rag-assistant.git](https://github.com/Udbhav9/gitlab-policy-rag-assistant.git)
cd gitlab-policy-rag-assistant
pip install -r requirements.txt

```

### 2. Configure API Key

Set your Google AI Studio API key as an environment variable (or inside `.streamlit/secrets.toml` on Streamlit Community Cloud):

```bash
export GOOGLE_API_KEY="your_api_key_here"

```

### 3. Run the Assistant

```bash
streamlit run app.py

```

*(First launch automatically fetches the GitLab Handbook Markdown files, builds the local ChromaDB + BM25 index, and caches the FlashRank Cross-Encoder model.)*

### 4. Run Automated Evaluation (`Hit Rate @ 4` & `RAGAS`)

```bash
python -m eval.run_eval

```

---

## 🛠️ Tech Stack

* **LLM & Query Rewriting:** Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai`)
* **Embeddings & Reranking:** `sentence-transformers/all-MiniLM-L6-v2` + `FlashRank` (`ms-marco-MiniLM-L-12-v2`)
* **Hybrid Retrieval:** ChromaDB (Vector) + `rank-bm25` (Lexical) + Reciprocal Rank Fusion
* **Evaluation & UI:** RAGAS (`Faithfulness`, `ResponseRelevancy`), Streamlit Community Cloud

```

<ElicitationsGroup message="Want to finish off the remaining repo files or prep for interviews?">
  <Elicitation label="Update eval/test_qa.json and eval/run_eval.py for the 12-doc index" query="Update eval/test_qa.json and eval/run_eval.py so they match the current 12-doc index and measure Hit Rate @ 4 before vs. after FlashRank Cross-Encoder reranking."/>
  <Elicitation label="Practice 6 technical interview Q&As on this RAG system" query="Give me 6 technical interview questions a recruiter or ML engineer will ask about my Hybrid RAG + FlashRank Cross-Encoder project, along with sharp, concise answers."/>
</ElicitationsGroup>

```
