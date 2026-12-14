# NitiRAG — Classical Statecraft & Philosophy Explorer

## 1. Project Description

NitiRAG is a minimal, strictly grounded Retrieval-Augmented Generation (RAG) command-line application that answers questions about classical Indian statecraft, governance, diplomacy, and philosophy exclusively from the assigned 50-page compendium (`arthashastra_and_gita_compendium_50p.pdf`).

## 2. Problem Statement

General-purpose LLMs frequently answer historical or philosophical questions from pretraining memory rather than a specific source text, leading to unverified claims or fabricated citations. NitiRAG solves this by:

- Indexing the assigned PDF locally in ChromaDB with 1-based page metadata.
- Retrieving relevant passages and adjacent context locally.
- Using Gemini strictly to extract verbatim supporting quotations from the retrieved context.
- Validating every quotation and chunk ID in Python before returning an answer, and returning `[not found]` whenever the text does not support a complete answer.

## 3. RAG Architecture

```mermaid
flowchart LR
    A[Assigned PDF] --> B[Text Extraction via PyMuPDF]
    B --> C[Page-Scoped Chunking & Overlap]
    C --> D[Local Embeddings: all-MiniLM-L6-v2]
    D --> E[Persistent ChromaDB: niti_corpus]

    Q[User Question] --> QE[Local Query Embedding]
    QE --> R[ChromaDB Retrieval + Adjacent Chunks]
    R --> G[Gemini API: Structured Evidence JSON]
    G --> V[Python Evidence Validation]
    V --> O[Answer + 1-based Page Sources or not found]
```

## 4. Technology Stack

- **Language:** Python 3.12 (`.venv`)
- **PDF Extraction:** `pymupdf==2.2`
- **Vector Database:** `chromadb==1.5.9` (`PersistentClient`, cosine similarity)
- **Local Embeddings:** ChromaDB `DefaultEmbeddingFunction` (`all-MiniLM-L6-v2`, 384-dim)
- **Answer Generation:** `google-genai==3.9.0` using `gemini-3.5-flash-lite`
- **Configuration:** `python-dotenv==1.2.4`
- **Testing:** Python standard library `unittest`

> **Privacy Boundary:** PDF parsing, chunking, embedding generation, and vector storage all run locally. Gemini is used exclusively to identify supporting quotations from the retrieved excerpts for a given question; the full PDF is never uploaded.

## 5. Folder Structure

```text
NitiRAG/
├── data/
│   └── arthashastra_and_gita_compendium_50p.pdf   # Local only (gitignored)
├── screenshots/
│   └── execution.png
├── chroma_db/                                     # Local only (gitignored)
├── ingest.py
├── rag.py
├── main.py
├── test_rag.py
├── results.json
├── requirements.txt
├── .env                                           # Local only (gitignored)
├── .env.example
├── .gitignore
└── README.md
```

## 6. Installation & Reproduction

1. **Create and activate the virtual environment:**

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Supply the assigned PDF locally:**

   Place `arthashastra_and_gita_compendium_50p.pdf` inside `data/`.

3. **Configure environment variables:**

   Copy `.env.example` to `.env` and set your Gemini API key and model:

   ```dotenv
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   PDF_PATH=data/arthashastra_and_gita_compendium_50p.pdf
   CHROMA_DB_PATH=chroma_db
   TOP_K=5
   ```

4. **Run ingestion, assessment, and tests:**

   ```bash
   python ingest.py
   python main.py --assessment
   python -m unittest -v
   ```

   Other CLI modes:
   - Interactive mode: `python main.py` (type `exit` to quit)
   - Single question: `python main.py --question "What are the seven limbs of state?"`

## 7. Ingestion, Chunking, Embeddings & Persistence

- **PDF Ingestion (`ingest.py`):** Opens the 50-page PDF with PyMuPDF, validates readability, preserves 1-based page numbers, normalizes whitespace, and strips only exact repeated running headers/footers.
- **Chunking Strategy:** Splits each page independently into ~120-word chunks with ~30-word overlap along line/sentence boundaries, producing 99 chunks (`page_XXX_chunk_YYY`) with `{page, chunk_index, source}` metadata. Keeping chunks within single pages guarantees accurate page citations.
- **Local Embeddings & ChromaDB:** Uses ChromaDB's local `DefaultEmbeddingFunction` (`all-MiniLM-L6-v2`) with cosine similarity (`hnsw:space: cosine`) in collection `niti_corpus`.
- **Database Persistence:** Stores a SHA-256 hash of the PDF and an ingestion configuration fingerprint in collection metadata. Subsequent runs reuse `chroma_db/` without regenerating document embeddings (`Existing DB reused : True`), and rebuild cleanly if the PDF or chunk settings change.

## 8. Retrieval, Gemini Generation & Grounding

- **Retrieval (`rag.py`):** Embeds the question locally, queries top `TOP_K` (5) chunks, and fetches adjacent same-page chunks (`chunk_index ± 1`) so multi-chunk numbered lists are not truncated.
- **Gemini Answer Generation:** Calls `gemini-3.5-flash-lite` at `temperature=0.0` with strict system instructions, structured JSON output (`{"found": bool, "evidence": [{"chunk_id": str, "quote": str}]}`), and no external tools or web search.
- **Evidence Validation:** Python verifies that every cited `chunk_id` exists in the retrieved set and every `quote` appears verbatim in that chunk after whitespace normalization. The final answer is constructed directly from verified quotations, and `sources` are derived strictly from ChromaDB page metadata. Operational/API errors raise `RuntimeError` instead of returning `[not found]`.

### Required Public Function

```python
def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
```

- Supported answer: `{"answer": "<verified excerpts>", "sources": [8]}`
- Unsupported answer: `{"answer": "[not found]", "sources": []}`

## 9. Assessment Questions & Results Comparison

All five questions were executed via `python main.py --assessment` and saved to `results.json`.

| Q# | Question | Expected Answer | Actual Generated Answer | Expected Source | Actual Source | Status |
|---|---|---|---|---|---|---|
| **Q1** | According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state? | 1. Swamin, 2. Amatya, 3. Janapada, 4. Durga, 5. Kosha, 6. Danda or Bala, 7. Mitra | `1. Swamin (The Sovereign Ruler or King) ... 7. Mitra (The Steadfast Foreign Ally)` | Page 8 | Page 8 | **Pass** |
| **Q2** | In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal? | `[not found]` | `[not found]` | None (`[]`) | None (`[]`) | **Pass** |
| **Q3** | How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations? | 3 categories: Nisrishtarthah, Parimitarthah, Shasanaharah | `In diplomatic missions, envoys (Dutas) are classified into exactly three distinct categories... 1. Nisrishtarthah ... 2. Parimitarthah ... 3. Shasanaharah ...` | Page 19 | Page 19 | **Pass** |
| **Q4** | What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects? | Tortoise (`kurma`) drawing its head and limbs inside its shell | `In Chapter 2 of the philosophical dialogue, the sage of steady wisdom (Sthitaprajna) ... is explicitly compared to a tortoise (kurma) drawing its head and limbs entirely inside its protective shell.` | Page 36 | Page 36 | **Pass** |
| **Q5** | Which political coalition won the 2024 Indian General Election? | `[not found]` | `[not found]` | None (`[]`) | None (`[]`) | **Pass** |

## 10. Automated Test Results

Executed `python -m unittest -v`:

- **16 tests run in 11.632s — `OK` (all 16 passed).**
- Verified 50-page PDF ingestion, real 384-dim embeddings, page metadata integrity, cross-process persistence, non-duplication on re-ingestion, all 5 assessment questions, quote/chunk-ID rejection, unrelated question `[not found]`, paraphrased retrieval, prompt-injection resistance, and operational error propagation.

## 11. Execution Evidence

Real terminal execution output from `python ingest.py` and `python main.py --assessment`:

```text
=== NitiRAG Ingestion Summary ===
PDF pages processed : 50
Chunks created      : 99
Embeddings stored   : 99
Collection name     : niti_corpus
Database location   : /Users/apple/Desktop/Gen-AI-Biweekly-Test-02/chroma_db
Existing DB reused  : True

=== NitiRAG Assessment Execution ===

[Q1] According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?
Answer:
1. Swamin (The Sovereign Ruler or King)
2. Amatya (The Council of Ministers and High Officials)
3. Janapada (The Territory and its Settled Population)
4. Durga (The Fortified Capital and Defensive Strongholds)
5. Kosha (The Royal Treasury and Financial Reserves)
6. Danda or Bala (The Standing Army and Coercive Authority)
7. Mitra (The Steadfast Foreign Ally)
Sources: Page 8

[Q2] In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?
Answer:
[not found]
Sources: None

[Q3] How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?
Answer:
In diplomatic missions, envoys (Dutas) are classified into exactly three distinct categories based on their level of authority:
1. Nisrishtarthah: A Plenipotentiary Ambassador endowed with full ministerial
qualifications and discretionary authority to negotiate treaties.
2. Parimitarthah: An Envoy Extraordinary entrusted with a strictly limited,
predefined mission.
3. Shasanaharah: A Royal Messenger or Bearer of Dispatches authorized only to
deliver written decrees.
Sources: Page 19

[Q4] What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?
Answer:
In Chapter 2 of the philosophical dialogue, the sage of steady wisdom
(Sthitaprajna) who completely withdraws their senses from external sense objects
is explicitly compared to a tortoise (kurma) drawing its head and limbs entirely
inside its protective shell.
Sources: Page 36

[Q5] Which political coalition won the 2024 Indian General Election?
Answer:
[not found]
Sources: None

Saved assessment results to /Users/apple/Desktop/Gen-AI-Biweekly-Test-02/results.json
```

## 12. Limitations & Confidentiality

- **Grounding Limitations:** Extractive quote validation prevents the model from inventing facts outside retrieved chunks, but it does not mathematically guarantee zero errors if a retrieved passage is misinterpreted as answering a different question.
- **Confidentiality:** `arthashastra_and_gita_compendium_50p.pdf`, `chroma_db/`, `.env`, and `.venv/` are excluded via `.gitignore` and must remain local.
