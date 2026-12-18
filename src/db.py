from __future__ import annotations

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

EMBEDDING_DIM = 768


def connect(database_url: str) -> psycopg.Connection:
    conn = psycopg.connect(database_url, row_factory=dict_row)
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection, sql_path: Path) -> None:
    sql = sql_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def delete_source(conn: psycopg.Connection, source_file: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM document_chunks WHERE source_file = %s",
            (source_file,),
        )
        return cur.rowcount


def insert_chunk(
    conn: psycopg.Connection,
    source_file: str,
    chunk_index: int,
    content: str,
    embedding: list[float],
) -> None:
    if len(embedding) != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM}-dim embedding, got {len(embedding)}. "
            "Use OLLAMA_EMBED_MODEL=nomic-embed-text or change sql/init.sql."
        )
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO document_chunks (source_file, chunk_index, content, embedding)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (source_file, chunk_index)
            DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding
            """,
            (source_file, chunk_index, content, embedding),
        )


def similarity_search(
    conn: psycopg.Connection,
    query_embedding: list[float],
    top_k: int,
    source_file: str | None = None,
) -> list[dict]:
    filter_sql = ""
    params: list = [query_embedding, query_embedding, top_k]
    if source_file:
        filter_sql = "AND source_file = %s"
        params = [query_embedding, query_embedding, source_file, top_k]

    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                source_file,
                chunk_index,
                content,
                1 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            WHERE TRUE {filter_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            params,
        )
        rows = cur.fetchall()
    return list(rows)