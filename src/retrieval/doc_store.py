"""Index API documentation and compare normalized embedding vectors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import resolve_path


class ApiDocStore:
    def __init__(
        self,
        inventory_csv: str | Path,
        embedding_client,
        *,
        exclude_map_datapipes: bool = True,
    ):
        self.embedding_client = embedding_client

        path = resolve_path(inventory_csv)
        df = pd.read_csv(path, encoding="utf-8")

        if exclude_map_datapipes:
            is_map = (
                df["api_name"]
                .astype(str)
                .str.contains(r"\.datapipes\.map\.", regex=True, na=False)
            )
            if int(is_map.sum()) > 0:
                df = df[~is_map].reset_index(drop=True)

        self.docs: list[dict[str, str]] = [
            {
                "api_name": _clean(row.get("api_name")),
                "signature": _clean(row.get("api_full_name")),
                "description": _clean(row.get("api_description")),
                "example": _clean(row.get("api_example")),
            }
            for _, row in df.iterrows()
        ]
        if not self.docs:
            raise ValueError(f"No API docs loaded from {path}")

        self.api_names: list[str] = [d["api_name"] for d in self.docs]
        self._index: dict[str, int] = {name: i for i, name in enumerate(self.api_names)}

        mat = self._load_doc_embeddings(df)
        if mat.shape[0] != len(self.docs):
            raise ValueError(
                f"Doc embedding count ({mat.shape[0]}) != num docs ({len(self.docs)})"
            )

        self._emb = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)

    def _load_doc_embeddings(self, df: pd.DataFrame) -> np.ndarray:
        model_id = str(getattr(self.embedding_client, "model_id", "")).lower()
        if "ada-002" in model_id and "embedding" in df.columns:
            try:
                return np.asarray([json.loads(e) for e in df["embedding"]], dtype=float)
            except (TypeError, ValueError):
                pass
        doc_texts = [self._doc_text(d) for d in self.docs]
        return np.asarray(
            self.embedding_client.embed(doc_texts, use_cache=True), dtype=float
        )

    @staticmethod
    def _doc_text(d: dict[str, str]) -> str:
        short = d["api_name"].split(".")[-1] if d["api_name"] else ""
        if d["description"]:
            return f"{short}: {d['description']}" if short else d["description"]
        return d["signature"] or short

    def __len__(self) -> int:
        return len(self.docs)

    def __contains__(self, api_name: str) -> bool:
        return api_name in self._index

    def doc(self, api_name: str) -> dict[str, str]:
        return self.docs[self._index[api_name]]

    def embed_query(self, query: str) -> np.ndarray:
        q = np.asarray(self.embedding_client.embed_single(query), dtype=float)
        return q / (np.linalg.norm(q) + 1e-12)

    def sim_all(self, q_norm: np.ndarray) -> np.ndarray:
        return self._emb @ q_norm

    def top_n(self, q_norm: np.ndarray, n: int) -> list[tuple[str, float]]:
        sims = self.sim_all(q_norm)
        n = min(n, len(self.docs))
        idx = np.argsort(-sims)[:n]
        return [(self.api_names[i], float(sims[i])) for i in idx]

    def sim_of(self, api_name: str, sims: np.ndarray) -> float:
        i = self._index.get(api_name)
        return float(sims[i]) if i is not None else 0.0


def _clean(v: Any) -> str:
    s = str(v).strip()
    return "" if s.lower() == "nan" else s
