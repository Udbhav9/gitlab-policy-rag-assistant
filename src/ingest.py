import os
import re
import shutil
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

def clean_markdown(text: str) -> str:
    # Remove YAML/TOML frontmatter
    text = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
    # Remove Hugo shortcodes like {{< alert ... >}}
    text = re.sub(r"\{\{[<%].*?[>%]\}\}", " ", text, flags=re.DOTALL)
    return text.strip()

def build_vector_store(force_rebuild: bool = False) -> int:
    if not force_rebuild and BM25_CORPUS_PATH.exists() and os.path.exists(CHROMA_DIR):
        with open(BM25_CORPUS_PATH, "rb") as f:
            return len(pickle.load(f))

    if force_rebuild:
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)
        shutil.rmtree(DATA_DIR, ignore_errors=True)

    if force_rebuild or not DATA_DIR.exists() or not list(DATA_DIR.rglob("*.md")):
        download_handbook(force=force_rebuild)

    headers_to_split_on = [("#", "H1"), ("##", "H2"), ("###", "H3")]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
    )

    all_chunks: list[Document] = []

    for md_file in DATA_DIR.rglob("*.md"):
        department = md_file.parent.name
        source_file = md_file.name
        raw_text = md_file.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_markdown(raw_text)
        if len(cleaned) < 100:
            continue

        parent_sections = md_splitter.split_text(cleaned)

        for parent_doc in parent_sections:
            section_parts = [
                parent_doc.metadata.get(h) for h in ("H1", "H2", "H3") if parent_doc.metadata.get(h)
            ]
            section_title = " > ".join(section_parts) if section_parts else "General"
            full_section = parent_doc.page_content

            sub_chunks = text_splitter.split_documents([parent_doc])
            for chunk in sub_chunks:
                idx = full_section.find(chunk.page_content[:120])
                if idx != -1:
                    start = max(0, idx - 500)
                    end = min(len(full_section), idx + 1300)
                    window_context = full_section[start:end]
                else:
                    window_context = full_section[:1800]

                chunk.metadata = {
                    "source": source_file,
                    "department": department,
                    "section": section_title,
                    "parent_context": window_context,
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
