from __future__ import annotations

import json
from typing import Any

import requests


class OllamaClient:
    def __init__(
        self,
        host: str,
        chat_model: str,
        embed_model: str,
        *,
        chat_timeout: int = 600,
        num_predict: int = 512,
    ) -> None:
        self.host = host
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.chat_timeout = chat_timeout
        self.num_predict = num_predict

    def embed(self, text: str) -> list[float]:
        for url, payload in (
            (
                f"{self.host}/api/embeddings",
                {"model": self.embed_model, "prompt": text},
            ),
            (
                f"{self.host}/api/embed",
                {"model": self.embed_model, "input": text},
            ),
        ):
            response = requests.post(url, json=payload, timeout=120)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            data = response.json()
            embedding = data.get("embedding")
            if embedding:
                return embedding
            embeddings = data.get("embeddings")
            if embeddings and embeddings[0]:
                return embeddings[0]
            if "error" in data:
                raise RuntimeError(data["error"])
        raise RuntimeError(
            f"Could not embed text with model {self.embed_model}. "
            "Run: ollama pull nomic-embed-text"
        )

    def chat(self, system: str, user: str) -> str:
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "stream": True,
            "think": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "num_predict": self.num_predict,
            },
        }
        try:
            return self._chat_stream(payload)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 400:
                payload.pop("think", None)
                return self._chat_stream(payload)
            raise

    def _chat_stream(self, payload: dict[str, Any]) -> str:
        parts: list[str] = []
        with requests.post(
            f"{self.host}/api/chat",
            json=payload,
            stream=True,
            timeout=(30, self.chat_timeout),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                msg = data.get("message") or {}
                chunk = msg.get("content")
                if chunk:
                    parts.append(chunk)
                if data.get("done"):
                    break
        content = "".join(parts).strip()
        if not content:
            raise RuntimeError("Ollama returned an empty reply. Is the model loaded?")
        return content