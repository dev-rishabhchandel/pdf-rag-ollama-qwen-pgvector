# RAG Project — How It Works (HLD + LLD)

This document explains the **Rag** example end to end: what Retrieval-Augmented Generation (RAG) means here, how the pieces connect, and a **Low Level Design (LLD)** of each module.

**Stack:** PDF → chunks → embeddings (Ollama) → PostgreSQL + pgvector → retrieve → answer (Ollama `qwen3.5:4b`).

---

## 1. What problem this solves

You have one or more **PDF files** (HR manuals, resumes, policies). You want to **ask questions in natural language** and get answers that:

1. Prefer **facts from your PDFs** when the question matches that content.
2. Can optionally fall back to **general knowledge** when the PDFs are not relevant (default **hybrid** mode).

This is classic **RAG**: instead of stuffing the entire PDF into the LLM context window, you **store small pieces (chunks)** in a database, **search** for pieces similar to the question, and only send those pieces to the LLM.

---

## 2. High Level Design (HLD)

### 2.1 System context

```mermaid
flowchart TB
    subgraph User
        CLI[CLI: ingest.py / query.py]
    end

    subgraph App["Python app (src/)"]
        PDF[pdf_loader]
        CFG[config]
        OLL[ollama_client]
        DBL[db]
    end

    subgraph External
        Ollama[Ollama :11434]
        PG[(PostgreSQL + pgvector)]
    end

  CLI --> PDF
    CLI --> OLL
    CLI --> DBL
    CFG --> CLI
    PDF --> OLL
    OLL --> Ollama
    DBL --> PG
```

### 2.2 Two main flows

| Flow | Entry point | Ollama models used | PostgreSQL |
|------|-------------|-------------------|------------|
| **Ingest (index)** | `python src/ingest.py file.pdf` | **Embed only** (`nomic-embed-text`) | INSERT chunks + vectors |
| **Query (ask)** | `python src/query.py "..."` | **Embed** + **Chat** (`qwen3.5:4b`) | SELECT top-K similar chunks |

### 2.3 Ingest pipeline (sequence)

```mermaid
sequenceDiagram
    participant U as User
    participant I as ingest.py
    participant P as pdf_loader
    participant O as OllamaClient
    participant D as db.py
    participant DB as PostgreSQL

    U->>I: ingest.py path/to/doc.pdf
    I->>P: load_pdf_text(path)
    P-->>I: full text string
    I->>P: chunk_text(text, size, overlap)
    P-->>I: list of chunk strings
    loop Each chunk index
        I->>O: embed(chunk)
        O->>Ollama: POST /api/embeddings or /api/embed
        Ollama-->>O: vector[768]
        O-->>I: embedding
        I->>D: insert_chunk(...)
        D->>DB: INSERT ... ON CONFLICT UPDATE
    end
    I-->>U: Done
```

### 2.4 Query pipeline (sequence)

```mermaid
sequenceDiagram
    participant U as User
    participant Q as query.py
    participant O as OllamaClient
    participant D as db.py
    participant DB as PostgreSQL
    participant L as Ollama chat

    U->>Q: query.py "question"
    Q->>O: embed(question)
    O->>Ollama: embed API
    Ollama-->>O: query vector
    Q->>D: similarity_search(vector, top_k)
    D->>DB: ORDER BY cosine distance LIMIT K
    DB-->>D: rows + similarity scores
    D-->>Q: hits
    Q->>Q: decide prompt (rag-only / relevant / low relevance)
    Q->>O: chat(system, user_message)
    O->>L: POST /api/chat (stream, think=false)
    L-->>O: token stream
    O-->>Q: full answer text
    Q-->>U: print context panel + markdown answer
```

---

## 3. Low Level Design (LLD)

### 3.1 Repository layout

```
Rag/
├── sql/init.sql          # DB schema + pgvector index
├── .env                  # secrets & tuning (from .env.example)
├── src/
│   ├── config.py         # Settings from environment
│   ├── pdf_loader.py     # PDF → text → chunks
│   ├── ollama_client.py  # HTTP client for Ollama
│   ├── db.py             # PostgreSQL + pgvector operations
│   ├── ingest.py         # CLI: indexing
│   └── query.py          # CLI: RAG + hybrid LLM
└── docs/
    └── ARCHITECTURE_AND_LLD.md   # this file
```

**Dependency direction (no cycles):**

```
ingest.py  ──► config, pdf_loader, ollama_client, db
query.py   ──► config, ollama_client, db
db         ──► psycopg, pgvector
ollama_client ──► requests
pdf_loader ──► pypdf
```

There is **no shared “RAG service” class** — logic lives in the two CLIs plus small library modules. That keeps the example easy to read.

---

### 3.2 `config.py`

**Responsibility:** Load runtime settings once per process.

| Type | Name | Source | Purpose |
|------|------|--------|---------|
| `Settings` | dataclass (frozen) | — | Immutable config snapshot |
| `get_settings()` | function | `.env` + `os.environ` | Build `Settings` |

**Important fields:**

| Field | Default | Used by |
|-------|---------|---------|
| `database_url` | local Postgres | `db.connect` |
| `ollama_host` | `http://127.0.0.1:11434` | `OllamaClient` |
| `chat_model` | `qwen3.5:4b` | `OllamaClient.chat` |
| `embed_model` | `nomic-embed-text` | `OllamaClient.embed` |
| `chunk_size` / `chunk_overlap` | 800 / 150 | `chunk_text` |
| `top_k` | 5 | `similarity_search` |
| `min_similarity` | 0.55 | `query.ask` relevance gate |
| `chat_timeout` / `num_predict` | 600 / 512 | Ollama chat limits |
| `max_llm_context_chars` | 6000 | truncate context before LLM |

**LLD note:** `load_dotenv()` runs at import time, so running `python src/ingest.py` from project root still picks up `.env`.

---

### 3.3 `pdf_loader.py`

**Responsibility:** Turn a PDF file into a list of text chunks for embedding.

#### `load_pdf_text(path: Path) -> str`

1. Validate file exists and suffix is `.pdf`.
2. `PdfReader` from **pypdf** iterates `reader.pages`.
3. `page.extract_text()` per page (text-based PDFs only; scanned images need OCR, not implemented).
4. Join pages with `\n\n`.
5. Error if result is empty.

#### `chunk_text(text, chunk_size, overlap) -> list[str]`

**Algorithm:** Sliding window over characters (not tokens).

```
start = 0
while start < len(text):
    end = min(start + chunk_size, len(text))
    append text[start:end] (stripped)
    start = end - overlap   # overlap preserves continuity across chunk boundaries
```

| Parameter | Role |
|-----------|------|
| `chunk_size` | Max characters per chunk |
| `overlap` | Characters repeated between consecutive chunks so sentences split across boundaries still appear whole in at least one chunk |

**Design trade-off:** Character chunking is simple but may cut words/sentences mid-way; overlap mitigates that without a tokenizer.

---

### 3.4 `ollama_client.py`

**Responsibility:** Thin HTTP adapter to a local Ollama server.

#### Class: `OllamaClient`

| Method | HTTP | Input | Output |
|--------|------|-------|--------|
| `embed(text)` | `POST /api/embeddings` or `/api/embed` | chunk or question string | `list[float]` length 768 |
| `chat(system, user)` | `POST /api/chat` (streaming) | prompts | final assistant string |

**`embed` LLD:**

1. Try legacy endpoint with `"prompt"`.
2. If 404, try newer endpoint with `"input"`.
3. Parse `embedding` or `embeddings[0]`.
4. Raise if model missing (`ollama pull nomic-embed-text`).

**`chat` LLD:**

1. Build payload: `stream: true`, `think: false` (disables long hidden reasoning on Qwen-style models when supported).
2. `options.num_predict` caps output tokens.
3. `_chat_stream` reads newline-delimited JSON chunks until `done: true`.
4. If server returns 400 on `think`, retry without that field.

**Why streaming:** Reduces risk of a single long blocking read; tokens arrive incrementally until `done`.

---

### 3.5 `db.py`

**Responsibility:** PostgreSQL access and vector similarity search.

#### Constant

- `EMBEDDING_DIM = 768` — must match `nomic-embed-text` and `vector(768)` in SQL.

#### `connect(database_url)`

1. `psycopg.connect` with `dict_row` (rows as dicts).
2. `register_vector(conn)` so Python lists map to pgvector type.

#### `init_schema(conn, sql_path)`

Executes full `sql/init.sql` file (extension + table + indexes).

#### `insert_chunk(...)`

- Validates embedding length === 768.
- `INSERT ... ON CONFLICT (source_file, chunk_index) DO UPDATE` → **re-ingest same file + index updates** that chunk in place.

#### `similarity_search(conn, query_embedding, top_k, source_file?)`

**SQL idea:** pgvector operator `<=>` is **cosine distance** when indexed with `vector_cosine_ops`.

```sql
1 - (embedding <=> query_vector) AS similarity   -- higher = more similar
ORDER BY embedding <=> query_vector
LIMIT top_k
```

Optional `AND source_file = %s` when `--source` is passed on CLI.

**Index:** HNSW index on `embedding` for approximate fast search on large tables.

---

### 3.6 Data model (`sql/init.sql`)

**Table: `document_chunks`**

| Column | Type | Meaning |
|--------|------|---------|
| `id` | BIGSERIAL | Surrogate key |
| `source_file` | TEXT | PDF filename (not full path) |
| `chunk_index` | INT | 0..N-1 order in file |
| `content` | TEXT | Raw chunk text |
| `embedding` | vector(768) | Dense semantic representation |
| `created_at` | TIMESTAMPTZ | Insert time |

**Constraint:** `UNIQUE (source_file, chunk_index)` — one row per chunk slot per file.

**Indexes:**

- HNSW on `embedding` for similarity search.
- B-tree on `source_file` for filtered queries.

---

### 3.7 `ingest.py` (indexing CLI)

#### `ingest_pdf(pdf_path, replace)`

| Step | Action |
|------|--------|
| 1 | `get_settings()` |
| 2 | `OllamaClient(...)` |
| 3 | `load_pdf_text` → `chunk_text` |
| 4 | Open DB connection |
| 5 | If `--replace`: `delete_source` by filename |
| 6 | For each chunk: `embed` → `insert_chunk` → **commit per chunk** (simple crash recovery; slower than batch) |

#### `main()` CLI

| Flag | Effect |
|------|--------|
| `pdf` (positional) | Path to PDF |
| `--replace` | Delete existing rows for that filename first |
| `--init-db` | Run `init.sql` before ingest |

**LLD note:** Ingest never calls `chat()` — only the embedding model runs during indexing.

---

### 3.8 `query.py` (RAG + hybrid LLM CLI)

#### Prompt constants

| Name | When used |
|------|-----------|
| `RAG_ONLY_SYSTEM` | `--rag-only`: answer **only** from PDF context |
| `HYBRID_SYSTEM` | Default: PDF if relevant, else general knowledge with disclosure |

#### Helper functions

| Function | Purpose |
|----------|---------|
| `build_context(hits)` | Format retrieved rows for display and (sometimes) LLM |
| `truncate_context(context, max_chars)` | Limit characters sent to LLM when context is relevant |

#### `ask(question, source_file, rag_only)` — decision logic

This is the **core LLD** for query behavior:

```mermaid
flowchart TD
    A[Start ask] --> B[embed question]
    B --> C{DB search OK?}
    C -->|exception| D[hits = empty]
    C -->|ok| E[hits from similarity_search]
    D --> F{hits empty?}
    E --> F
    F -->|yes| G[LLM: user = question only]
    F -->|no| H[best_score = max similarity]
    H --> I{rag_only?}
    I -->|yes| J[user = PDF context + question]
    I -->|no| K{best_score >= min_similarity?}
    K -->|yes| L[user = truncated context + question]
    K -->|no| M[user = question only + note PDFs irrelevant]
    G --> N[ollama.chat]
    J --> N
    L --> N
    M --> N
    N --> O[Print Markdown answer]
```

**Behaviors explained:**

1. **No chunks in DB** → still calls LLM (hybrid / rag-only system prompt applies).
2. **Chunks found, high similarity** → sends truncated PDF context + question (true RAG).
3. **Chunks found, low similarity** → **does not** paste PDF text into the LLM prompt (avoids noise and timeouts); general-knowledge answer instead. Retrieved chunks still print in the **panel** for transparency.
4. **`--rag-only`** → always sends context; system prompt forbids outside knowledge.

#### `main()` CLI

| Flag | Effect |
|------|--------|
| `question` | Natural language query |
| `--source` | Restrict vector search to one `source_file` |
| `--init-db` | Apply schema |
| `--rag-only` | Disable general-knowledge fallback |

---

## 4. End-to-end example (mental trace)

**Ingest** `nasscom-hr-manual-2016 copy.pdf`:

1. Text extracted → say 400 chunks (depends on length).
2. Each chunk embedded → 400 rows in `document_chunks` with same `source_file` name.

**Query:** `"What is the leave policy?"`

1. Question embedded to vector `q`.
2. DB returns top 5 chunks with similarity e.g. 0.72, 0.68, …
3. `0.72 >= 0.55` → **relevant** → LLM gets those HR manual excerpts + question.
4. Qwen answers citing leave rules from context.

**Query:** `"Who was the first prime minister of India?"`

1. Top chunks might be ~0.50 similarity (resumes / unrelated PDFs).
2. `0.50 < 0.55` → **low relevance** → LLM gets **only the question** (hybrid prompt).
3. Answer from general knowledge; message states it is not from uploaded PDFs.

---

## 5. Configuration reference

See `.env.example`. Tuning guide:

| Knob | Increase effect | Decrease effect |
|------|-----------------|-----------------|
| `CHUNK_SIZE` | More context per chunk, fewer rows | More granular search, more rows |
| `CHUNK_OVERLAP` | More redundancy, better boundary coverage | Less storage / embed time |
| `TOP_K` | More context for LLM, slower/larger prompt | Less noise, may miss facts |
| `MIN_SIMILARITY` | Stricter “use PDF” gate | More questions answered from PDF text |
| `MAX_LLM_CONTEXT_CHARS` | More PDF in prompt | Faster chat, less timeout risk |
| `OLLAMA_NUM_PREDICT` | Longer answers | Faster generation |

---

## 6. Failure modes and how the code handles them

| Symptom | Cause | Code / fix |
|---------|-------|------------|
| `TypeError: str \| None` on Python 3.9 | Union syntax | `from __future__ import annotations` in modules |
| Embedding model not found | `nomic-embed-text` not pulled | `ollama pull nomic-embed-text` |
| Dimension mismatch | Wrong embed model | Align `EMBEDDING_DIM` and `vector(N)` in SQL |
| Empty PDF | Scanned PDF | OCR not in scope |
| Chat ReadTimeout | Huge prompt + slow local model | Low-relevance skip + `think: false` + limits |
| RAG says “don’t know” on `--rag-only` | Context has no answer | Expected; use hybrid default |

---

## 7. Possible extensions (not implemented)

These would be the next LLD steps in a production system:

- **Batch embed** and single transaction on ingest.
- **Metadata** (page number, section title) per chunk.
- **Re-ranker** (cross-encoder) after vector search.
- **Citation enforcement** (answer must quote chunk IDs).
- **API layer** (FastAPI) instead of CLI only.
- **OCR pipeline** for image PDFs.

---

## 8. Quick command map

```bash
# Index
python src/ingest.py ./pdf/my-doc.pdf --init-db
python src/ingest.py ./pdf/my-doc.pdf --replace

# Query (hybrid default)
python src/query.py "Summarize leave policy"
python src/query.py "Question" --source "my-doc.pdf"

# PDF-only answers
python src/query.py "Question" --rag-only
```

For PostgreSQL install and Ollama setup, see [README.md](../README.md).