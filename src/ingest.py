import os
import re
import pickle
from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from fetch_data import download_handbook

DATA_DIR = Path("data/handbook")
CHROMA_DIR = "chroma_db"
BM25_CORPUS_PATH = Path("chroma_db/bm25_docs.pkl")

def strip_frontmatter(text: str) -> str:
    return re.sub(r"^---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)

def build_vector_store(force_rebuild: bool = False) -> int:
    if not force_rebuild and BM25_CORPUS_PATH.exists() and os.path.exists(CHROMA_DIR):
        with open(BM25_CORPUS_PATH, "rb") as f:
            return len(pickle.load(f))

    if not DATA_DIR.exists() or not list(DATA_DIR.rglob("*.md")):
        download_handbook()

    headers_to_split_on = [("#", "H1"), ("##", "H2"), ("###", "H3")]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
    )

    all_chunks: list[Document] = []

    for md_file in DATA_DIR.rglob("*.md"):
        department = md_file.parent.name
        source_file = md_file.name
        raw_text = md_file.read_text(encoding="utf-8", errors="ignore")
        clean_text = strip_frontmatter(raw_text)

        # Parent sections (full H1/H2/H3 block)
        parent_sections = md_splitter.split_text(clean_text)

        for parent_doc in parent_sections:
            section_parts = [
                parent_doc.metadata.get(h) for h in ("H1", "H2", "H3") if parent_doc.metadata.get(h)
            ]
            section_title = " > ".join(section_parts) if section_parts else "General"
            parent_text = parent_doc.page_content[:2400]

            sub_chunks = text_splitter.split_documents([parent_doc])
            for chunk in sub_chunks:
                chunk.metadata = {
                    "source": source_file,
                    "department": department,
                    "section": section_title,
                    "parent_context": parent_text,
                }
                all_chunks.append(chunk)

    if not all_chunks:
        raise RuntimeError("No markdown files could be loaded into data/handbook/.")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name="gitlab_handbook",
    )

    os.makedirs(CHROMA_DIR, exist_ok=True)
    with open(BM25_CORPUS_PATH, "wb") as f:
        pickle.dump(all_chunks, f)

    return len(all_chunks)

if __name__ == "__main__":
    count = build_vector_store(force_rebuild=True)
    print(f"Indexed {count} chunks into {CHROMA_DIR}/.")
