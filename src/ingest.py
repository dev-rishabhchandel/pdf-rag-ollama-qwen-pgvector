from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.progress import track

from config import get_settings
from db import connect, delete_source, init_schema, insert_chunk
from ollama_client import OllamaClient
from pdf_loader import chunk_text, load_pdf_text

console = Console()
ROOT = Path(__file__).resolve().parent.parent


def ingest_pdf(pdf_path: Path, replace: bool) -> None:
    settings = get_settings()
    ollama = OllamaClient(
        settings.ollama_host,
        settings.chat_model,
        settings.embed_model,
        chat_timeout=settings.chat_timeout,
        num_predict=settings.num_predict,
    )
    source_name = pdf_path.name

    text = load_pdf_text(pdf_path)
    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    console.print(f"[green]PDF[/green] {source_name}: {len(chunks)} chunks")

    with connect(settings.database_url) as conn:
        if replace:
            removed = delete_source(conn, source_name)
            if removed:
                console.print(f"Removed {removed} existing chunks for {source_name}")
        conn.commit()

        for index, chunk in enumerate(track(chunks, description="Embedding")):
            embedding = ollama.embed(chunk)
            insert_chunk(conn, source_name, index, chunk, embedding)
            conn.commit()

    console.print("[bold green]Done.[/bold green] PDF is indexed in PostgreSQL.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a PDF into pgvector RAG store")
    parser.add_argument("pdf", type=Path, help="Path to your PDF file")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete existing chunks for this filename before re-ingesting",
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Apply sql/init.sql before ingest",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.init_db:
        sql_path = ROOT / "sql" / "init.sql"
        with connect(settings.database_url) as conn:
            init_schema(conn, sql_path)
        console.print("[green]Schema applied.[/green]")

    ingest_pdf(args.pdf.resolve(), args.replace)


if __name__ == "__main__":
    main()