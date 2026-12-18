"""Index the directed graph for transition and neighborhood queries."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from src.utils import read_json


class APIGraph:
    def __init__(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        node_out_degree: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ):
        self._nodes: dict[str, dict[str, Any]] = {
            str(n["cluster_id"]): n for n in nodes
        }

        self._out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._in: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in edges:
            ed = dict(e)
            self._out[str(e["source"])].append(ed)
            self._in[str(e["target"])].append(ed)
        for lst in self._out.values():
            lst.sort(key=lambda e: e.get("probability", 0.0), reverse=True)
        for lst in self._in.values():
            lst.sort(key=lambda e: e.get("raw_count", 0), reverse=True)

        self._in_total: dict[str, int] = {
            tgt: sum(int(e.get("raw_count", 0)) for e in lst)
            for tgt, lst in self._in.items()
        }

        self._node_out_degree: dict[str, Any] = node_out_degree or {}
        self.meta: dict[str, Any] = meta or {}

    @classmethod
    def from_file(cls, path: str | Path) -> APIGraph:
        d = read_json(path)
        meta = {
            k: d[k]
            for k in ("version", "num_clusters", "num_edges", "construction_params")
            if k in d
        }
        return cls(
            nodes=d["nodes"],
            edges=d["edges"],
            node_out_degree=d.get("node_out_degree"),
            meta=meta,
        )

    def has_node(self, cluster_id: str) -> bool:
        return str(cluster_id) in self._nodes

    def name_of(self, cluster_id: str) -> str:
        node = self._nodes.get(str(cluster_id))
        return str(node.get("name", "")) if node else ""

    def total_transitions(self, cluster_id: str) -> int:
        return int(
            self._node_out_degree.get(str(cluster_id), {}).get("total_transitions", 0)
        )

    def edge(self, source: str, target: str) -> dict[str, Any] | None:
        for e in self._out.get(str(source), []):
            if str(e["target"]) == str(target):
                return e
        return None

    def successor_rank(self, source: str, target: str) -> int | None:
        for i, e in enumerate(self._out.get(str(source), []), start=1):
            if str(e["target"]) == str(target):
                return i
        return None

    def successors(
        self, cluster_id: str, top_n: int | None = None
    ) -> list[dict[str, Any]]:
        lst = self._out.get(str(cluster_id), [])
        return list(lst[:top_n]) if top_n is not None else list(lst)

    def out_degree(self, cluster_id: str) -> int:
        return len(self._out.get(str(cluster_id), []))

    def predecessors(
        self, cluster_id: str, top_n: int | None = None
    ) -> list[dict[str, Any]]:
        lst = self._in.get(str(cluster_id), [])
        return list(lst[:top_n]) if top_n is not None else list(lst)

    def in_degree(self, cluster_id: str) -> int:
        return len(self._in.get(str(cluster_id), []))

    def incoming_total(self, cluster_id: str) -> int:
        return self._in_total.get(str(cluster_id), 0)
