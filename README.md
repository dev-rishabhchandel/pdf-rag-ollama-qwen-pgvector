# PDF RAG with Ollama (Qwen) + PostgreSQL (pgvector)

Local RAG example: ingest a PDF, store chunk embeddings in PostgreSQL, answer questions with **qwen3.5:4b** via Ollama.

**Architecture & LLD:** [docs/ARCHITECTURE_AND_LLD.md](docs/ARCHITECTURE_AND_LLD.md) — how the code works, sequence diagrams, module-level design, and query decision logic.

## Architecture

```mermaid
flowchart LR
  PDF[Your PDF] --> Ingest[ingest.py]
  Ingest --> Embed[nomic-embed-text]
  Embed --> PG[(PostgreSQL + pgvector)]
  Question[Your question] --> Query[query.py]
  Query --> Embed2[Embed question]
  Embed2 --> PG
  PG --> Context[Top-K chunks]
  Context --> Qwen[qwen3.5:4b]
  Qwen --> Answer[Answer]
```

## Prerequisites

- macOS (commands below use Homebrew)
- [Ollama](https://ollama.com) running locally
- Python 3.9+ (3.11+ recommended; on 3.9 use the project as-is with `from __future__ import annotations` in `src/`)

### Pull Ollama models

```bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

Chat uses **qwen3.5:4b**. Embeddings use **nomic-embed-text** (768 dimensions, matches `sql/init.sql`).

---

## PostgreSQL: install and setup (all commands)

### 1. Install PostgreSQL and pgvector (Homebrew)

```bash
brew update
brew install postgresql@16
brew install pgvector
```

### 2. Add PostgreSQL to your PATH (zsh)

```bash
echo 'export PATH="/opt/homebrew/opt/postgresql@16/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

On Intel Macs, Homebrew prefix is often `/usr/local` instead of `/opt/homebrew`:

```bash
echo 'export PATH="/usr/local/opt/postgresql@16/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
```

### 3. Start PostgreSQL service

```bash
brew services start postgresql@16
```

Check status:

```bash
brew services list | grep postgresql
pg_isready -h localhost -p 5432
```

### 4. Create database role and database

```bash
createuser -s rag_user 2>/dev/null || true
psql postgres -c "ALTER USER rag_user WITH PASSWORD 'rag_password';"
createdb -O rag_user rag_db
```

If `createuser` fails because the role exists, only run the `ALTER USER` and `createdb` lines.

### 5. Enable pgvector extension

```bash
psql "postgresql://rag_user:rag_password@localhost:5432/rag_db" -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### 6. Apply RAG schema

From this project root:

```bash
psql "postgresql://rag_user:rag_password@localhost:5432/rag_db" -f sql/init.sql
```

### 7. Verify

```bash
psql "postgresql://rag_user:rag_password@localhost:5432/rag_db" -c "\dx"
psql "postgresql://rag_user:rag_password@localhost:5432/rag_db" -c "\dt"
```

You should see extension `vector` and table `document_chunks`.

### Optional: stop / restart PostgreSQL

```bash
brew services stop postgresql@16
brew services restart postgresql@16
```

### Optional: connect with psql interactive shell

```bash
psql "postgresql://rag_user:rag_password@localhost:5432/rag_db"
```

Inside `psql`:

```sql
SELECT COUNT(*) FROM document_chunks;
\q
```

### Docker alternative (PostgreSQL + pgvector)

If you prefer Docker instead of Homebrew:

```bash
docker run -d --name rag-pg \
  -e POSTGRES_USER=rag_user \
  -e POSTGRES_PASSWORD=rag_password \
  -e POSTGRES_DB=rag_db \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

Then run schema:

```bash
psql "postgresql://rag_user:rag_password@localhost:5432/rag_db" -f sql/init.sql
```

---

## Python app setup

```bash
cd /Users/rishabhchandel/Documents/my_development/Rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` if your database URL or Ollama host differs.

---

## Usage

### 1. Ingest your PDF

```bash
cd /Users/rishabhchandel/Documents/my_development/Rag
source .venv/bin/activate
python src/ingest.py /path/to/your/document.pdf --init-db
```

Re-ingest the same file after changes:

```bash
python src/ingest.py /path/to/your/document.pdf --replace
```

### 2. Ask questions

```bash
python src/query.py "What is this document mainly about?"
python src/query.py "Summarize section about billing" --source document.pdf
```

---

## Troubleshooting

| Issue | Fix |
|--------|-----|
| `connection refused` on 5432 | `brew services start postgresql@16` |
| `extension "vector" is not available` | Install `pgvector` (Homebrew or Docker image `pgvector/pgvector`) |
| Ollama 404 / model not found | `ollama pull qwen3.5:4b` and `ollama pull nomic-embed-text` |
| Empty PDF text | Scanned PDFs need OCR (not included in this minimal example) |
| Embedding dimension error | Keep `nomic-embed-text` or update `vector(768)` in `sql/init.sql` to match your embed model |

---

## Environment variables

See `.env.example`:

- `DATABASE_URL` — PostgreSQL connection string
- `OLLAMA_HOST` — default `http://127.0.0.1:11434`
- `OLLAMA_CHAT_MODEL` — default `qwen3.5:4b`
- `OLLAMA_EMBED_MODEL` — default `nomic-embed-text`
- `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` — retrieval tuning