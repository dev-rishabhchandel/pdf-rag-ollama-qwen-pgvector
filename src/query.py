from __future__ import annotations

import argparse
from pathlib import Path

import requests
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from config import get_settings
from db import connect, init_schema, similarity_search
from ollama_client import OllamaClient

console = Console()
ROOT = Path(__file__).resolve().parent.parent

RAG_ONLY_SYSTEM = """You are a helpful assistant. Answer using ONLY the provided document context.
If the context does not contain enough information, say you do not know based on the document.
Do not invent facts. Keep answers concise."""

HYBRID_SYSTEM = """You are a helpful assistant. The user may attach context from uploaded PDFs.

- If the document context clearly answers the question, use it and note that the answer comes from the documents.
- If the context is irrelevant or insufficient, answer from general knowledge and say the answer is not from the uploaded PDFs.
- Do not invent document facts. Keep answers concise."""


def truncate_context(context: str, max_chars: int) -> str:
    if len(context) <= max_chars:
        return context
    return context[:max_chars] + "\n\n[... context truncated for faster LLM ...]"


def build_context(hits: list[dict]) -> str:
    blocks: list[str] = []
    for i, row in enumerate(hits, start=1):
        blocks.append(
            f"[Chunk {i} | file={row['source_file']} | score={row['similarity']:.3f}]\n"
            f"{row['content']}"
        )
    return "\n\n---\n\n".join(blocks)


def ask(question: str, source_file: str | None, rag_only: bool) -> None:
    settings = get_settings()
    ollama = OllamaClient(
        settings.ollama_host,
        settings.chat_model,
        settings.embed_model,
        chat_timeout=settings.chat_timeout,
        num_predict=settings.num_predict,
    )

    hits: list[dict] = []
    try:
        query_embedding = ollama.embed(question)
        with connect(settings.database_url) as conn:
            hits = similarity_search(
                conn, query_embedding, settings.top_k, source_file=source_file
            )
    except Exception as exc:
        console.print(f"[yellow]RAG lookup skipped:[/yellow] {exc}")

    system = RAG_ONLY_SYSTEM if rag_only else HYBRID_SYSTEM

    if not hits:
        console.print(
            "[yellow]No document chunks found — answering with LLM only.[/yellow]"
        )
        answer = ollama.chat(system, question)
        console.print(Markdown(answer))
        return

    context = build_context(hits)
    best_score = max(float(row["similarity"]) for row in hits)
    relevant = best_score >= settings.min_similarity

    llm_context = truncate_context(context, settings.max_llm_context_chars)

    if rag_only:
        user_message = f"""Context from PDF:

{llm_context}

Question: {question}"""
    elif relevant:
        user_message = f"""Relevant context from PDFs (best match score {best_score:.3f}):

{llm_context}

Question: {question}"""
    else:
        console.print(
            f"[yellow]Low relevance (best score {best_score:.3f} < "
            f"{settings.min_similarity}) — skipping PDF text in the LLM prompt.[/yellow]"
        )
        user_message = (
            f"{question}\n\n"
            "(Note: uploaded PDFs did not match this question; answer from general knowledge "
            "and mention it is not from the documents.)"
        )

    console.print(Panel(context, title="Retrieved context", expand=False))
    try:
        with console.status("[bold green]Waiting for Ollama..."):
            answer = ollama.chat(system, user_message)
    except requests.exceptions.ReadTimeout:
        console.print(
            "[red]Ollama chat timed out.[/red] Try: smaller model, "
            "`OLLAMA_NUM_PREDICT=256`, or `ollama run qwen3.5:4b` once to warm the model."
        )
        raise

    console.print(Markdown(answer))


def main() -> None:
    parser = argparse.ArgumentParser(description="Query your PDF RAG (Ollama + PostgreSQL)")
    parser.add_argument("question", help="Your question about the PDF")
    parser.add_argument(
        "--source",
        default=None,
        help="Limit search to one PDF filename (e.g. handbook.pdf)",
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Apply sql/init.sql before query",
    )
    parser.add_argument(
        "--rag-only",
        action="store_true",
        help="Answer only from PDF context (no general knowledge fallback)",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.init_db:
        sql_path = ROOT / "sql" / "init.sql"
        with connect(settings.database_url) as conn:
            init_schema(conn, sql_path)

    ask(args.question, args.source, rag_only=args.rag_only)


if __name__ == "__main__":
    main()