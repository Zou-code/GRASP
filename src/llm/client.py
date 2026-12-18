"""Chat and embedding clients for OpenAI-compatible services."""

import hashlib
import json
import os
from dataclasses import asdict

from openai import OpenAI

from src.llm.base import ChatMessage, ChatResponse
from src.utils import ROOT, save_json


def connect(settings):
    names = [settings["api_key_env"], settings["base_url_env"]]
    missing = [name for name in names if not os.getenv(name, "").strip()]
    if missing:
        raise ValueError("Set " + ", ".join(missing) + " in .env or your shell.")
    key, url = (os.environ[name].strip() for name in names)
    return OpenAI(api_key=key, base_url=url, timeout=120.0, max_retries=3)


class ChatClient:
    def __init__(self, settings):
        self.model_id = settings["model_id"]
        self.thinking = settings.get("thinking")
        self.client = connect(settings)

    def chat_single(
        self, messages, *, temperature, max_tokens, use_cache=False, **kwargs
    ):
        """Always request a fresh completion. Only public document vectors are cached."""
        if self.thinking:
            kwargs["extra_body"] = {"thinking": {"type": self.thinking}}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        result = self.client.chat.completions.create(
            model=self.model_id,
            messages=[asdict(m) if isinstance(m, ChatMessage) else m for m in messages],
            temperature=temperature,
            **kwargs,
        )
        choice = result.choices[0]
        if not choice.message.content:
            raise ValueError(
                f"Empty chat response (finish reason {choice.finish_reason})."
            )
        return ChatResponse(
            choice.message.content,
            choice.finish_reason,
            getattr(result.usage, "prompt_tokens", 0),
            getattr(result.usage, "completion_tokens", 0),
        )


class EmbeddingClient:
    def __init__(self, settings):
        self.model_id = settings["model_id"]
        self.batch_size = settings["batch_size"]
        self.client = connect(settings)

    def embed(self, texts, use_cache=False):
        key = json.dumps([str(self.client.base_url), self.model_id, texts]).encode()
        path = ROOT / ".cache" / (hashlib.sha256(key).hexdigest() + ".json")
        if use_cache and path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        vectors = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            result = self.client.embeddings.create(
                model=self.model_id, input=batch, encoding_format="float"
            )
            items = sorted(result.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError("The embedding service returned incomplete indices.")
            vectors.extend(item.embedding for item in items)
        if use_cache:
            path.parent.mkdir(exist_ok=True)
            save_json(path, vectors)
        return vectors

    def embed_single(self, text):
        return self.embed([text])[0]
