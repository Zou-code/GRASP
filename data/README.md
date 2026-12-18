# TorchData resources

| File | Purpose |
| --- | --- |
| `API_inventory_v0.6.csv` | 101 API records with signatures, documentation, examples, source URLs and 1,536-dimensional text-embedding-ada-002 vectors |
| `functional_name_map.json` | Functional method aliases used by the AST matcher |
| `api_clusters_with_descriptions.json` | 25 curated functional clusters, with descriptions and membership |
| `api_sequences.csv` | Ordered API names and coarse source labels, without repository paths, raw function bodies or task IDs |
| `api_graph.json` | Directed cluster graph used by the public pipeline |

## Scope and provenance

The inventory targets TorchData 0.6. See the `api_url` column for documentation
references. The upstream merged sequence file contained 733 sequences labeled
`own` from the project's mining pipeline, 253 labeled `external` from a second
corpus and 100 labeled `benchmark` from TorchData-Manual reference solutions.
The latter matched all 100 evaluation task IDs. Only the first two groups are
included here. This filter alone cannot rule out incidental duplication in the
source corpora. The curated clusters are unchanged.

Both graph construction and the API frequency prior consume the same 986
sequences. The builder maps API calls to clusters, collapses consecutive repeats,
counts transitions and normalizes each edge by the full outgoing count of its
source cluster. It prunes edges below 3 observations or 0.05 conditional
probability and keeps at most 8 outgoing edges per cluster. The result has
1,560 observed transitions and 76 retained edges.

## Rebuild

From the repository root, run `python scripts/build_graph.py --check` to compare
the entire reconstructed graph with the bundled JSON. Run
`python scripts/build_graph.py` to replace the local graph with a fresh build.
The script reads input paths and thresholds from `configs/grasp.yaml`.
Rebuild after changing the sequence file so the graph and prior remain aligned.

Raw code collection, external corpus ingestion and human cluster review are
outside the rebuild step. The graph construction package provides functions
for extracting calls from Python source and preparing cluster prompts. The
rebuild uses the frozen outputs of those upstream steps.
