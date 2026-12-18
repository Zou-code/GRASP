"""Rebuild the directed graph from curated clusters and ordered API calls."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graph_construction.graph_builder import build_graph_from_sequences
from src.utils import config, read_json, resolve_path, save_json


def build_graph(cfg):
    sequences = pd.read_csv(
        resolve_path(cfg["retrieval"]["usage_prior"]["sequences_file"])
    )
    clusters = read_json(cfg["planning"]["cluster_catalog"])["clusters"]
    graph, _ = build_graph_from_sequences(sequences, clusters, **cfg["graph"])
    stats = graph["sequence_stats"]
    if (
        stats["num_sequences_used"] != len(sequences)
        or stats["num_unknown_api_occurrences"]
    ):
        raise ValueError(
            "Check sequence JSON and API membership in the cluster catalog."
        )
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare with the bundled graph without writing.",
    )
    args = parser.parse_args()
    cfg = config()
    graph = build_graph(cfg)
    path = resolve_path(cfg["planning"]["graph_file"])
    if args.check:
        if graph != read_json(path):
            raise SystemExit("Bundled graph differs from the rebuilt graph.")
        print("Graph verified.")
    else:
        save_json(path, graph)
        print(f"Saved {path}")
    print(
        f"{graph['num_clusters']} clusters, {graph['num_edges']} edges, "
        f"{graph['total_transitions']} observed transitions."
    )


if __name__ == "__main__":
    main()
