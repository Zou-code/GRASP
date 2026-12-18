"""Count, normalize and prune directed transitions between functional clusters."""

import json
import logging
from collections import defaultdict
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

EdgeCount = tuple[str, str, int]
EdgeProb = dict[str, Any]


def build_api_to_cluster_index(clusters: list[dict[str, Any]]) -> dict[str, str]:
    index: dict[str, str] = {}
    for cluster in clusters:
        cid = cluster.get("cluster_id", "")
        for member in cluster.get("members", []):
            api_name = member.get("api_name", "")
            if api_name and cid:
                if api_name in index:
                    logger.warning(
                        f"API '{api_name}' appears in multiple clusters; "
                        f"keeping first assignment ({index[api_name]})"
                    )
                else:
                    index[api_name] = cid
    return index


def map_api_sequence_to_cluster_sequence(
    api_sequence: list[str],
    api_to_cluster: dict[str, str],
    collapse_consecutive: bool = True,
) -> list[str]:
    cluster_seq: list[str] = []
    for api_name in api_sequence:
        cid = api_to_cluster.get(api_name)
        if cid is None:
            continue
        if collapse_consecutive and cluster_seq and cluster_seq[-1] == cid:
            continue
        cluster_seq.append(cid)
    return cluster_seq


def count_edge_transitions(
    cluster_sequences: list[list[str]],
) -> dict[tuple[str, str], int]:
    edge_counts: dict[tuple[str, str], int] = defaultdict(int)

    for seq in cluster_sequences:
        for i in range(len(seq) - 1):
            source = seq[i]
            target = seq[i + 1]

            if source == target:
                continue
            edge_counts[(source, target)] += 1

    return dict(edge_counts)


def normalize_to_conditional_probability(
    edge_counts: dict[tuple[str, str], int],
) -> tuple[dict[tuple[str, str], float], dict[str, int]]:
    out_degree_totals: dict[str, int] = defaultdict(int)
    for (source, _target), count in edge_counts.items():
        out_degree_totals[source] += count

    edge_probs: dict[tuple[str, str], float] = {}
    for (source, target), count in edge_counts.items():
        total = out_degree_totals[source]
        if total > 0:
            edge_probs[(source, target)] = count / total
        else:
            edge_probs[(source, target)] = 0.0

    return edge_probs, dict(out_degree_totals)


def prune_edges(
    edge_counts: dict[tuple[str, str], int],
    edge_probs: dict[tuple[str, str], float],
    min_probability: float = 0.05,
    top_n_per_node: int = 8,
    min_raw_count: int = 3,
) -> dict[tuple[str, str], float]:
    """Prune by count, conditional probability and rank without renormalizing."""
    edges_by_source: dict[str, list[tuple[str, float, int]]] = defaultdict(list)
    for (source, target), prob in edge_probs.items():
        count = edge_counts.get((source, target), 0)
        edges_by_source[source].append((target, prob, count))

    kept_edges: dict[tuple[str, str], float] = {}
    for source, out_edges in edges_by_source.items():
        out_edges.sort(key=lambda x: (-x[1], -x[2], x[0]))

        n_kept = 0
        for target, prob, count in out_edges:
            if prob < min_probability:
                continue
            if count < min_raw_count:
                continue
            if n_kept >= top_n_per_node:
                break
            kept_edges[(source, target)] = prob
            n_kept += 1

    return kept_edges


def assemble_graph(
    clusters: list[dict[str, Any]],
    edge_counts_full: dict[tuple[str, str], int],
    edge_probs_full: dict[tuple[str, str], float],
    edge_probs_pruned: dict[tuple[str, str], float],
    out_degree_totals: dict[str, int],
    construction_params: dict[str, Any],
    sequence_stats: dict[str, Any],
) -> dict[str, Any]:
    nodes = []
    for cluster in clusters:
        cid = cluster.get("cluster_id", "")
        nodes.append(
            {
                "cluster_id": cid,
                "name": cluster.get("name", ""),
                "short_description": cluster.get("short_description", ""),
                "long_description": cluster.get("long_description", ""),
                "representative_api": cluster.get("representative_api", ""),
                "keywords": cluster.get("keywords", []),
                "members": cluster.get("members", []),
            }
        )

    edges = []
    for (source, target), prob in edge_probs_pruned.items():
        raw_count = edge_counts_full.get((source, target), 0)
        edges.append(
            {
                "source": source,
                "target": target,
                "probability": round(prob, 6),
                "raw_count": raw_count,
                "out_degree_total": out_degree_totals.get(source, 0),
            }
        )

    edges.sort(key=lambda e: (e["source"], -e["probability"]))

    node_out_degree: dict[str, dict[str, int]] = {}
    for cluster in clusters:
        cid = cluster["cluster_id"]

        n_out_edges = sum(1 for e in edges if e["source"] == cid)
        node_out_degree[cid] = {
            "total_transitions": out_degree_totals.get(cid, 0),
            "num_out_edges_kept": n_out_edges,
            "num_out_edges_before_pruning": sum(
                1 for (s, _) in edge_probs_full if s == cid
            ),
        }

    total_transitions = sum(edge_counts_full.values())

    return {
        "version": "public-1",
        "num_clusters": len(nodes),
        "num_edges": len(edges),
        "num_edges_before_pruning": len(edge_probs_full),
        "total_transitions": total_transitions,
        "sequence_stats": sequence_stats,
        "construction_params": construction_params,
        "nodes": nodes,
        "edges": edges,
        "node_out_degree": node_out_degree,
    }


def build_graph_from_sequences(
    sequences_df: pd.DataFrame,
    clusters: list[dict[str, Any]],
    min_probability: float = 0.05,
    top_n_per_node: int = 8,
    min_raw_count: int = 3,
    collapse_consecutive: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the graph and intermediate statistics for the given sequence table."""
    api_to_cluster = build_api_to_cluster_index(clusters)
    logger.info(f"Built api->cluster index: {len(api_to_cluster)} APIs covered")

    cluster_sequences: list[list[str]] = []
    n_unknown_apis = 0
    api_seq_lengths = []
    cluster_seq_lengths = []

    for _, row in sequences_df.iterrows():
        try:
            api_seq: list[str] = json.loads(row["api_sequence_json"])
        except (json.JSONDecodeError, TypeError):
            continue
        api_seq_lengths.append(len(api_seq))

        for api in api_seq:
            if api not in api_to_cluster:
                n_unknown_apis += 1

        cluster_seq = map_api_sequence_to_cluster_sequence(
            api_seq, api_to_cluster, collapse_consecutive=collapse_consecutive
        )
        cluster_sequences.append(cluster_seq)
        cluster_seq_lengths.append(len(cluster_seq))

    logger.info(f"Mapped {len(cluster_sequences)} API sequences -> cluster sequences")
    if n_unknown_apis > 0:
        logger.warning(
            f"Found {n_unknown_apis} API occurrences not covered by any cluster "
            f"(these were skipped)"
        )

    edge_counts = count_edge_transitions(cluster_sequences)
    logger.info(f"Counted {len(edge_counts)} distinct edges from transitions")

    edge_probs, out_degree_totals = normalize_to_conditional_probability(edge_counts)

    edge_probs_pruned = prune_edges(
        edge_counts=edge_counts,
        edge_probs=edge_probs,
        min_probability=min_probability,
        top_n_per_node=top_n_per_node,
        min_raw_count=min_raw_count,
    )
    logger.info(
        f"After pruning: {len(edge_probs_pruned)} edges remain "
        f"(removed {len(edge_probs) - len(edge_probs_pruned)} edges)"
    )

    construction_params = {
        "normalization": "conditional_probability",
        "min_probability": min_probability,
        "min_raw_count": min_raw_count,
        "top_n_per_node": top_n_per_node,
        "collapse_consecutive": collapse_consecutive,
    }

    sequence_stats = {
        "num_sequences_input": len(sequences_df),
        "num_sequences_used": len(cluster_sequences),
        "num_unknown_api_occurrences": n_unknown_apis,
        "avg_api_seq_length": (
            sum(api_seq_lengths) / len(api_seq_lengths) if api_seq_lengths else 0
        ),
        "avg_cluster_seq_length_after_collapse": (
            sum(cluster_seq_lengths) / len(cluster_seq_lengths)
            if cluster_seq_lengths
            else 0
        ),
    }

    graph = assemble_graph(
        clusters=clusters,
        edge_counts_full=edge_counts,
        edge_probs_full=edge_probs,
        edge_probs_pruned=edge_probs_pruned,
        out_degree_totals=out_degree_totals,
        construction_params=construction_params,
        sequence_stats=sequence_stats,
    )

    middle_stats = {
        "edge_counts": edge_counts,
        "edge_probs_full": edge_probs,
        "edge_probs_pruned": edge_probs_pruned,
        "out_degree_totals": out_degree_totals,
        "cluster_sequences": cluster_sequences,
    }

    return graph, middle_stats
