import os
import re
import time
import shutil
import pickle
from pathlib import Path
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from fetch_data import download_handbook

DATA_DIR = Path("data/handbook")
CHROMA_BASE_DIR = Path("chroma_db")
INDEX_BUNDLE_PATH = Path("chroma_db/index_bundle.pkl")

def clean_markdown(text: str) -> str:
    text = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
    text = re.sub(r"\{\{[<%].*?[>%]\}\}", " ", text, flags=re.DOTALL)
    return text.strip()

def build_vector_store(force_rebuild: bool = False) -> int:
    if not force_rebuild and INDEX_BUNDLE_PATH.exists():
        with open(INDEX_BUNDLE_PATH, "rb") as f:
            bundle = pickle.load(f)
        if os.path.exists(bundle["chroma_dir"]):
            return len(bundle["docs"])

    if force_rebuild:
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

    # Write to a fresh timestamped directory so Chroma's Rust SQLite handle never collides
    active_chroma_dir = str(CHROMA_BASE_DIR / f"store_{int(time.time())}")
    os.makedirs(active_chroma_dir, exist_ok=True)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=active_chroma_dir,
        collection_name="gitlab_handbook",
    )

    with open(INDEX_BUNDLE_PATH, "wb") as f:
        pickle.dump({"chroma_dir": active_chroma_dir, "docs": all_chunks}, f)

    return len(all_chunks)
