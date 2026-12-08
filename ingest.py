# ingest.py

import os
import shutil

import fitz  # PyMuPDF
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

HEADER = "DR. BABASAHEB AMBEDKAR : WRITINGS AND SPEECHES"

def clean_text(text):
    """Remove the running header, blank lines and standalone page numbers."""
    lines = []
    for line in text.splitlines():
        line = line.replace(HEADER, "").strip()
        if not line:
            continue
        if line.isdigit() and len(line) <= 3:
            continue
        lines.append(line)
    return "\n".join(lines)




def load_pdf(path):
    """Read every page of the PDF and return one Document per page."""
    pdf = fitz.open(path)
    total_pages = len(pdf)
    documents = []

    for index in range(total_pages):
        text = clean_text(pdf[index].get_text("text"))
        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": os.path.basename(path),
                    "page": index + 1,
                },
            )
        )

    pdf.close()
    print(f"Loaded {len(documents)} non-empty pages out of {total_pages}")
    return documents


def split_documents(documents):
    """Split page text into overlapping chunks and number them."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for chunk_id, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = chunk_id

    print(f"Created {len(chunks)} chunks")
    return chunks


def build_vector_store(chunks):
    """Embed the chunks and save them to a local ChromaDB folder."""
    # Start fresh each time so chunks are not added twice.
    if os.path.exists(config.CHROMA_DIR):
        shutil.rmtree(config.CHROMA_DIR)

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Creating embeddings. This can take a few minutes on the first run.")
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.CHROMA_DIR,
    )

    print(f"Saved {store._collection.count()} vectors to '{config.CHROMA_DIR}'")
    return store


def main():
    if not os.path.exists(config.PDF_PATH):
        raise FileNotFoundError(f"Could not find {config.PDF_PATH} in the project folder")

    pages = load_pdf(config.PDF_PATH)
    chunks = split_documents(pages)
    build_vector_store(chunks)


if __name__ == "__main__":
    main()