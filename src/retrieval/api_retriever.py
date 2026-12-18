"""Combine Similarity Recall and Cluster Recall, then rank API candidates."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from src.planning.cluster_catalog import ClusterCatalog
from src.planning.graph_store import APIGraph
from src.retrieval.doc_store import ApiDocStore

logger = logging.getLogger(__name__)

_DEFAULT_SIM_TOP_N = 10
_DEFAULT_FINAL_TOP_K = 10
_DEFAULT_ALPHA = 0.5
_DEFAULT_CLUSTER_ENABLED = True
_DEFAULT_MAX_PER_CLUSTER: int | None = None

_DEFAULT_GS_SUPPORTED = 1.0
_DEFAULT_GS_IN_CLUSTER = 0.5
_DEFAULT_GS_SIM_ONLY = 0.0

_DEFAULT_FREQ_GAMMA = 0.0

_DEFAULT_MAX_IN_CLUSTER: int | None = None

_DEFAULT_REL_SCORE_FLOOR: float | None = None


def load_api_usage_prior(sequences_csv) -> dict[str, float]:
    """Scale log(1 + count) by the largest log count across the corpus."""
    import json as _json
    import math as _math

    import pandas as pd

    df = pd.read_csv(sequences_csv, encoding="utf-8")
    counts: dict[str, int] = {}
    for row, value in enumerate(df["api_sequence_json"], start=2):
        sequence = _json.loads(value)
        if not isinstance(sequence, list) or not all(
            isinstance(api, str) for api in sequence
        ):
            raise ValueError(f"Invalid API sequence at row {row}")
        for api in sequence:
            counts[api] = counts.get(api, 0) + 1
    if not counts:
        return {}
    max_log = _math.log1p(max(counts.values()))
    return {a: _math.log1p(c) / max_log for a, c in counts.items()}


@dataclass
class RetrievedAPI:
    api_name: str
    short_name: str
    rank: int
    final_score: float
    graph_score: float
    sim_score: float
    in_cluster: bool
    source: str
    usage_prior: float = 0.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubtaskRetrieval:
    index: int
    description: str
    cluster_id: str | None
    cluster_name: str
    candidates: list[RetrievedAPI] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "description": self.description,
            "cluster_id": self.cluster_id,
            "cluster_name": self.cluster_name,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def _cfg_get(cfg: Mapping[str, Any] | None, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    val = cfg.get(key, default) if hasattr(cfg, "get") else default
    return default if val is None else val


class APIRetriever:
    def __init__(
        self,
        doc_store: ApiDocStore,
        catalog: ClusterCatalog,
        graph: APIGraph,
        config: Mapping[str, Any] | None = None,
        api_freq: dict[str, float] | None = None,
    ):
        self.doc_store = doc_store
        self.catalog = catalog
        self.graph = graph
        self.api_freq: dict[str, float] = api_freq or {}

        cfg = config or {}
        dense = _cfg_get(cfg, "dense", {}) or {}
        clus = _cfg_get(cfg, "cluster_expansion", {}) or {}
        rank = _cfg_get(cfg, "ranking", {}) or {}
        gs = _cfg_get(rank, "graph_score", {}) or {}

        self.sim_top_n = int(_cfg_get(dense, "top_n", _DEFAULT_SIM_TOP_N))
        self.cluster_enabled = bool(_cfg_get(clus, "enabled", _DEFAULT_CLUSTER_ENABLED))
        self.max_per_cluster = _cfg_get(
            clus, "max_per_cluster", _DEFAULT_MAX_PER_CLUSTER
        )
        self.alpha = float(_cfg_get(rank, "alpha", _DEFAULT_ALPHA))
        self.final_top_k = int(_cfg_get(rank, "top_k", _DEFAULT_FINAL_TOP_K))
        self.gs_supported = float(
            _cfg_get(gs, "in_cluster_supported", _DEFAULT_GS_SUPPORTED)
        )
        self.gs_in_cluster = float(
            _cfg_get(gs, "in_cluster_only", _DEFAULT_GS_IN_CLUSTER)
        )
        self.gs_sim_only = float(_cfg_get(gs, "sim_only", _DEFAULT_GS_SIM_ONLY))

        self.freq_gamma = float(_cfg_get(rank, "freq_gamma", _DEFAULT_FREQ_GAMMA))

        self.max_in_cluster = _cfg_get(rank, "max_in_cluster", _DEFAULT_MAX_IN_CLUSTER)
        if self.max_in_cluster is not None:
            self.max_in_cluster = int(self.max_in_cluster)

        self.rel_score_floor = _cfg_get(
            rank, "rel_score_floor", _DEFAULT_REL_SCORE_FLOOR
        )
        if self.rel_score_floor is not None:
            self.rel_score_floor = float(self.rel_score_floor)

        self._cluster_members: dict[str, list[str]] = {}
        for c in self.catalog:
            present = [m for m in c.members if m in self.doc_store]
            self._cluster_members[c.cluster_id] = present

    def retrieve_for_plan(
        self, subtasks: list[Mapping[str, Any]]
    ) -> list[SubtaskRetrieval]:
        cluster_ids = [self._norm_cid(s.get("cluster_id")) for s in subtasks]
        results: list[SubtaskRetrieval] = []
        for i, sub in enumerate(subtasks):
            prev_cid = cluster_ids[i - 1] if i > 0 else None
            next_cid = cluster_ids[i + 1] if i < len(subtasks) - 1 else None
            results.append(
                self.retrieve_subtask(
                    index=int(sub.get("index", i + 1)),
                    description=str(sub.get("description", "")),
                    cluster_id=cluster_ids[i],
                    cluster_name=str(sub.get("cluster_name", "")),
                    prev_cluster_id=prev_cid,
                    next_cluster_id=next_cid,
                )
            )
        return results

    def retrieve_subtask(
        self,
        *,
        index: int,
        description: str,
        cluster_id: str | None,
        cluster_name: str = "",
        prev_cluster_id: str | None = None,
        next_cluster_id: str | None = None,
    ) -> SubtaskRetrieval:
        """Merge recall channels, rank candidates and apply per-step selection constraints."""
        q = self.doc_store.embed_query(description)
        sims = self.doc_store.sim_all(q)

        sim_recall = {name for name, _ in self.doc_store.top_n(q, self.sim_top_n)}

        cluster_members: list[str] = []
        if self.cluster_enabled and cluster_id:
            cluster_members = self._cluster_members.get(cluster_id, [])
            if self.max_per_cluster is not None:
                cluster_members = cluster_members[: int(self.max_per_cluster)]
        cluster_set = set(cluster_members)

        pool = cluster_set | sim_recall

        adjacent_supported = self._adjacent_transition_exists(
            cluster_id, prev_cluster_id, next_cluster_id
        )

        scored: list[RetrievedAPI] = []
        for api_name in pool:
            in_cluster = api_name in cluster_set
            in_sim = api_name in sim_recall
            if in_cluster and adjacent_supported:
                gscore = self.gs_supported
            elif in_cluster:
                gscore = self.gs_in_cluster
            else:
                gscore = self.gs_sim_only
            sscore = self.doc_store.sim_of(api_name, sims)
            usage = self.api_freq.get(api_name, 0.0)
            final = (
                self.alpha * gscore
                + (1.0 - self.alpha) * sscore
                + self.freq_gamma * usage
            )
            source = (
                "both"
                if (in_cluster and in_sim)
                else ("cluster" if in_cluster else "sim")
            )
            scored.append(
                RetrievedAPI(
                    api_name=api_name,
                    short_name=api_name.split(".")[-1],
                    rank=0,
                    final_score=round(final, 6),
                    graph_score=round(gscore, 6),
                    sim_score=round(sscore, 6),
                    in_cluster=in_cluster,
                    source=source,
                    usage_prior=round(usage, 6),
                    description=self.doc_store.doc(api_name).get("description", ""),
                )
            )

        scored.sort(
            key=lambda r: (-r.final_score, -int(r.in_cluster), -r.sim_score, r.api_name)
        )

        top: list[RetrievedAPI] = []
        top_score = scored[0].final_score if scored else 0.0
        n_in_cluster = 0
        for r in scored:
            if (
                self.rel_score_floor is not None
                and top_score > 0
                and r.final_score < self.rel_score_floor * top_score
            ):
                break
            if r.in_cluster and self.max_in_cluster is not None:
                if n_in_cluster >= self.max_in_cluster:
                    continue
                n_in_cluster += 1
            top.append(r)
            if len(top) >= self.final_top_k:
                break
        for r_i, r in enumerate(top, start=1):
            r.rank = r_i

        return SubtaskRetrieval(
            index=index,
            description=description,
            cluster_id=cluster_id,
            cluster_name=cluster_name,
            candidates=top,
        )

    def _adjacent_transition_exists(
        self,
        cur: str | None,
        prev: str | None,
        nxt: str | None,
    ) -> bool:
        if not cur:
            return False
        if prev and self.graph.edge(prev, cur) is not None:
            return True
        return bool(nxt and self.graph.edge(cur, nxt) is not None)

    @staticmethod
    def _norm_cid(cid: Any) -> str | None:
        if cid is None:
            return None
        s = str(cid).strip()
        return s or None
