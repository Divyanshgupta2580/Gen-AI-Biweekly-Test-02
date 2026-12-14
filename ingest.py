"""PDF ingestion pipeline for NitiRAG.

Extracts text from the assigned 50-page PDF, splits each page into overlapping
chunks, generates local All-MiniLM-L6-v2 embeddings via ChromaDB's default
embedding function, and persists them in a local ChromaDB collection.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
import pymupdf
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
COLLECTION_NAME = "niti_corpus"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE_WORDS = 120
CHUNK_OVERLAP_WORDS = 30


def resolve_project_path(raw_path: str) -> Path:
    """Resolve a relative path against the project root directory."""
    path = Path(raw_path)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def compute_sha256(file_path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def build_config_fingerprint() -> str:
    """Return a deterministic fingerprint for the ingestion configuration."""
    config = {
        "chunk_size_words": CHUNK_SIZE_WORDS,
        "chunk_overlap_words": CHUNK_OVERLAP_WORDS,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "collection_name": COLLECTION_NAME,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def clean_page_text(raw_text: str) -> str:
    """Normalize whitespace and safely remove repeated running headers/footers."""
    lines = []
    for line in raw_text.splitlines():
        stripped = re.sub(r"[ \t]+", " ", line).strip()
        if not stripped:
            lines.append("")
            continue
        # Remove only exact known running header/footer lines
        if stripped.startswith(
            "Compendium of Classical Statecraft & Philosophy: Arthashastra & Gita Selections - Official Refer"
        ):
            continue
        if re.fullmatch(r"Document Page \d+ of \d+", stripped):
            continue
        if re.fullmatch(r"Page \d+ of \d+ \| Confidential Assessment Corpus - Do Not Distribute", stripped):
            continue
        lines.append(stripped)

    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_into_units(text: str) -> list[str]:
    """Split page text into paragraph/line units, breaking very long units at sentences."""
    units: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped.split()) <= CHUNK_SIZE_WORDS:
            units.append(stripped)
        else:
            # Split long paragraphs on sentence boundaries while keeping words intact
            sentences = re.split(r"(?<=[.!?])\s+", stripped)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(sent.split()) <= CHUNK_SIZE_WORDS:
                    units.append(sent)
                else:
                    words = sent.split()
                    for start in range(0, len(words), CHUNK_SIZE_WORDS):
                        units.append(" ".join(words[start : start + CHUNK_SIZE_WORDS]))
    return units


def chunk_page_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    """Chunk a single page's text into ~120-word chunks with ~30-word overlap."""
    if not text.strip():
        return []

    total_words = len(text.split())
    if total_words <= chunk_size:
        return [text.strip()]

    units = split_into_units(text)
    chunks: list[str] = []
    current_units: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = len(unit.split())
        if current_units and current_words + unit_words > chunk_size:
            chunks.append("\n".join(current_units).strip())

            # Carry trailing units up to ~overlap words into the next chunk
            overlap_units: list[str] = []
            overlap_words = 0
            for prev_unit in reversed(current_units):
                prev_len = len(prev_unit.split())
                if overlap_units and overlap_words + prev_len > overlap:
                    break
                overlap_units.insert(0, prev_unit)
                overlap_words += prev_len

            current_units = overlap_units + [unit]
            current_words = overlap_words + unit_words
        else:
            current_units.append(unit)
            current_words += unit_words

    if current_units:
        final_chunk = "\n".join(current_units).strip()
        if not chunks or final_chunk != chunks[-1]:
            chunks.append(final_chunk)

    return chunks


def extract_pdf_chunks(pdf_path: Path) -> tuple[int, list[dict]]:
    """Read the PDF and return (page_count, list of chunk dicts)."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Assigned PDF not found at: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    try:
        if doc.needs_pass:
            raise ValueError("PDF is password-protected and cannot be read.")
        page_count = len(doc)
        if page_count == 0:
            raise ValueError("PDF contains zero pages.")

        all_chunks: list[dict] = []
        source_name = pdf_path.name

        for zero_idx in range(page_count):
            page_num = zero_idx + 1
            raw_text = doc[zero_idx].get_text("text")
            cleaned = clean_page_text(raw_text)
            page_chunks = chunk_page_text(cleaned)

            for chunk_idx, chunk_text in enumerate(page_chunks):
                chunk_id = f"page_{page_num:03d}_chunk_{chunk_idx:03d}"
                all_chunks.append(
                    {
                        "id": chunk_id,
                        "text": chunk_text,
                        "metadata": {
                            "page": page_num,
                            "chunk_index": chunk_idx,
                            "source": source_name,
                        },
                    }
                )
    finally:
        doc.close()

    return page_count, all_chunks


def ingest_pdf(force_rebuild: bool = False) -> dict:
    """Ingest the PDF into persistent ChromaDB, reusing existing embeddings if unchanged."""
    load_dotenv(BASE_DIR / ".env")

    pdf_path = resolve_project_path(
        os.getenv("PDF_PATH", "data/arthashastra_and_gita_compendium_50p.pdf")
    )
    chroma_path = resolve_project_path(os.getenv("CHROMA_DB_PATH", "chroma_db"))
    chroma_path.mkdir(parents=True, exist_ok=True)

    pdf_sha256 = compute_sha256(pdf_path)
    config_fp = build_config_fingerprint()

    client = chromadb.PersistentClient(path=str(chroma_path))
    embedding_fn = DefaultEmbeddingFunction()

    existing_names = [c.name for c in client.list_collections()]
    reused = False

    if not force_rebuild and COLLECTION_NAME in existing_names:
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)
        meta = collection.metadata or {}
        if (
            meta.get("pdf_sha256") == pdf_sha256
            and meta.get("config_fingerprint") == config_fp
            and collection.count() > 0
        ):
            reused = True
            stats = {
                "pages_processed": int(meta.get("pages_processed", 50)),
                "chunks_created": collection.count(),
                "embeddings_stored": collection.count(),
                "collection_name": COLLECTION_NAME,
                "database_path": str(chroma_path),
                "reused_existing_db": True,
            }
            return stats
        else:
            # Source or configuration changed; rebuild cleanly to avoid stale/duplicate chunks
            client.delete_collection(name=COLLECTION_NAME)

    pages_processed, chunks = extract_pdf_chunks(pdf_path)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={
            "hnsw:space": "cosine",
            "pdf_sha256": pdf_sha256,
            "config_fingerprint": config_fp,
            "pages_processed": pages_processed,
        },
    )

    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[item["id"] for item in batch],
            documents=[item["text"] for item in batch],
            metadatas=[item["metadata"] for item in batch],
        )

    stats = {
        "pages_processed": pages_processed,
        "chunks_created": len(chunks),
        "embeddings_stored": collection.count(),
        "collection_name": COLLECTION_NAME,
        "database_path": str(chroma_path),
        "reused_existing_db": reused,
    }
    return stats


def main() -> None:
    """Run PDF ingestion and print summary statistics."""
    stats = ingest_pdf()
    print("=== NitiRAG Ingestion Summary ===")
    print(f"PDF pages processed : {stats['pages_processed']}")
    print(f"Chunks created      : {stats['chunks_created']}")
    print(f"Embeddings stored   : {stats['embeddings_stored']}")
    print(f"Collection name     : {stats['collection_name']}")
    print(f"Database location   : {stats['database_path']}")
    print(f"Existing DB reused  : {stats['reused_existing_db']}")


if __name__ == "__main__":
    main()
