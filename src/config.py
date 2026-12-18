import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str
    ollama_host: str
    chat_model: str
    embed_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity: float
    chat_timeout: int
    num_predict: int
    max_llm_context_chars: int


def get_settings() -> Settings:
    return Settings(
        database_url=os.environ.get(
            "DATABASE_URL",
            "postgresql://rag_user:rag_password@localhost:5432/rag_db",
        ),
        ollama_host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/"),
        chat_model=os.environ.get("OLLAMA_CHAT_MODEL", "qwen3.5:4b"),
        embed_model=os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        chunk_size=int(os.environ.get("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", "150")),
        top_k=int(os.environ.get("TOP_K", "5")),
        min_similarity=float(os.environ.get("MIN_SIMILARITY", "0.55")),
        chat_timeout=int(os.environ.get("OLLAMA_CHAT_TIMEOUT", "600")),
        num_predict=int(os.environ.get("OLLAMA_NUM_PREDICT", "512")),
        max_llm_context_chars=int(os.environ.get("MAX_LLM_CONTEXT_CHARS", "6000")),
    )