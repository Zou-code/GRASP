"""Resolve cluster labels against the curated functional catalog."""

from __future__ import annotations

import difflib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from src.utils import read_json


@dataclass
class Cluster:
    cluster_id: str
    name: str
    short_description: str = ""
    long_description: str = ""
    keywords: list[str] = field(default_factory=list)
    representative_api: str = ""
    members: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "cluster_id": self.cluster_id,
            "name": self.name,
            "short_description": self.short_description,
            "long_description": self.long_description,
            "keywords": list(self.keywords),
            "representative_api": self.representative_api,
            "members": list(self.members),
        }


class ClusterCatalog:
    def __init__(self, clusters: list[Cluster]):
        self.clusters: list[Cluster] = list(clusters)

        self._by_id: dict[str, Cluster] = {
            self._norm_id(c.cluster_id): c for c in self.clusters
        }

        self._by_name: dict[str, Cluster] = {
            self._norm_name(c.name): c for c in self.clusters
        }

    @classmethod
    def from_file(cls, path: str | Path) -> ClusterCatalog:
        data = read_json(path)
        if isinstance(data, list):
            raw = data
        elif isinstance(data, dict) and "clusters" in data:
            raw = data["clusters"]
        elif isinstance(data, dict) and "nodes" in data:
            raw = data["nodes"]
        else:
            raise ValueError(
                f"Unrecognized cluster catalog format at {path}; "
                f"expected a list, or a dict with 'clusters' or 'nodes'."
            )

        clusters = [
            Cluster(
                cluster_id=str(c["cluster_id"]),
                name=str(c.get("name", "")),
                short_description=str(c.get("short_description", "")),
                long_description=str(c.get("long_description", "")),
                keywords=list(c.get("keywords", []) or []),
                representative_api=str(c.get("representative_api", "")),
                members=_extract_member_names(c.get("members", []) or []),
            )
            for c in raw
        ]
        if not clusters:
            raise ValueError(f"No clusters loaded from {path}")
        return cls(clusters)

    def __len__(self) -> int:
        return len(self.clusters)

    def __iter__(self) -> Iterator[Cluster]:
        return iter(self.clusters)

    def all_ids(self) -> list[str]:
        return [c.cluster_id for c in self.clusters]

    def get(self, cluster_id: str) -> Cluster | None:
        return self._by_id.get(self._norm_id(cluster_id))

    def render_for_prompt(
        self,
        include_keywords: bool = False,
        include_long: bool = False,
    ) -> str:
        lines: list[str] = []
        for c in self.clusters:
            desc = c.long_description if include_long else c.short_description
            line = f"- {c.cluster_id} | {c.name}: {desc}".rstrip()
            if include_keywords and c.keywords:
                line += f"  (keywords: {', '.join(c.keywords)})"
            lines.append(line)
        return "\n".join(lines)

    def resolve(
        self,
        cluster_id: str | None = None,
        cluster_name: str | None = None,
        fuzzy: bool = True,
    ) -> Cluster | None:
        if cluster_id:
            hit = self._by_id.get(self._norm_id(cluster_id))
            if hit is not None:
                return hit

        if cluster_name:
            hit = self._by_name.get(self._norm_name(cluster_name))
            if hit is not None:
                return hit

        if fuzzy and cluster_name:
            keys = list(self._by_name.keys())
            close = difflib.get_close_matches(
                self._norm_name(cluster_name), keys, n=1, cutoff=0.6
            )
            if close:
                return self._by_name[close[0]]

        return None

    @staticmethod
    def _norm_id(cluster_id: str) -> str:
        return str(cluster_id).strip().upper()

    @staticmethod
    def _norm_name(name: str) -> str:
        return str(name).strip().lower()


def _extract_member_names(members: list) -> list[str]:
    names: list[str] = []
    for m in members:
        if isinstance(m, dict):
            name = str(m.get("api_name", "")).strip()
        else:
            name = str(m).strip()
        if name:
            names.append(name)
    return names
