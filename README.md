# GRASP

**Graph-Guided Subtask Planning and API Retrieval for Library-Oriented Code Generation**

GRASP turns a natural-language requirement into a Python solution using TorchData 0.6.
It aligns subtasks with functional API clusters, refines their order using observed
transitions, retrieves candidate APIs and generates code with their signatures.

This repository includes the method, prebuilt resources, [examples](examples/) and
[historical results](results/README.md). It excludes benchmark runners, baseline
implementations, evaluation scripts and repair loops.

> **Graph provenance.** The public graph and frequency prior exclude 100 sequences
> explicitly marked as benchmark solutions. The research workspace also contained
> a graph built with those sequences. The archived results predate this rebuild.
> See [data provenance](data/README.md) before comparing runs.

## Quick start

Use a clean Python 3.9–3.12 environment. Run the commands from this directory.
The offline checks need no credentials, model calls or TorchData installation.

```bash
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 on Windows or source .venv/bin/activate on Unix.
python -m pip install -r requirements.txt
python scripts/build_graph.py --check
python -m unittest discover -s tests -v
```

Copy `.env.example` to `.env` and fill in the credentials for the services you use.
You can also set environment variables directly. Only this repository's own
`.env` is loaded. Keep it private.

| Chat selection | Model ID | Chat credentials |
| --- | --- | --- |
| `deepseek-v3.2` (default) | `deepseek-chat` | `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL` |
| `gpt-4o` | `gpt-4o` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
| `glm-4.7` | `glm-4.7` | `ZHIPU_API_KEY`, `ZHIPU_BASE_URL` |

Retrieval additionally uses `OPENAI_API_KEY` and `OPENAI_BASE_URL` for
`text-embedding-ada-002`. Use an OpenAI-compatible endpoint that serves the
specified model. Model identifiers are configurable in [configs](configs/).
Provider aliases may change over time.

```bash
python run_grasp.py --model gpt-4o --query "Wrap the input iterable in a TorchData DataPipe, shuffle its items with a buffer of 100 and return batches of four. Keep the final partial batch." --skeleton examples/skeleton.py
```

The skeleton is optional. To inspect the plan alone, use the following command.

```bash
python run_grasp.py --model deepseek-v3.2 --query "List CSV files in a directory, open them and parse their rows." --stop-after planning
```

A full request sends your requirement and planning context to the selected chat
provider, subtask descriptions to the embedding provider, and the optional
skeleton to the chat provider. API charges may apply. The application never
executes generated code. Review it before running it in a separate environment.

## Inspect a run

Each run creates a fresh directory under `outputs/`. Use `--output PATH` to
choose a new directory. Existing directories are refused to protect earlier runs.

| Stage | Files | Contents |
| --- | --- | --- |
| Initial planning | `initial_plan.json` | Ordered subtasks and aligned clusters |
| Plan Refinement | `refined_plan.json`, `graph_evidence.json` | Revised steps, Transition Support and Orchestration Patterns |
| Retrieval | `retrieved_apis.json` | Ranked candidates, sources and score components per step |
| Generation | `generated_code.py` | One extracted Python solution |

`--stop-after retrieval` runs both planning rounds and retrieval. The default
runs all four stages. Offline tests inject fixed responses and synthetic vectors
to check the interfaces without calling a service.

## Method

The [planning module](src/planning/) checks adjacent clusters for graph support.
It also supplies typical predecessors and successors to the second planning round.
The [retriever](src/retrieval/) merges the ten nearest API descriptions
(**Similarity Recall**) with members of the aligned cluster (**Cluster Recall**).

The default score is `0.25 × graph + 0.75 × cosine + 0.30 × usage`. Usage is
the log-normalized API occurrence count. A cluster member scores 1 on the graph
component when an adjacent transition is supported and 0.5 otherwise.
Other candidates score 0 on that component. The retriever keeps at most ten
candidates per step, at most two from the aligned cluster, and applies a relative
score threshold of 0.6 when the leading score is positive.

The [generator](src/generation/) supplies the refined plan and candidate signatures
to the chat model. The [method configuration](configs/grasp.yaml) sets temperatures
of 0.2 for decomposition, 0.3 for refinement and 0.2 for single-solution generation.
Historical multi-sample experiments used a separate sampling protocol.

## Offline resources

See [data/README.md](data/README.md) for the graph inputs, filtering choices and
rebuild instructions. All source and data paths are relative to this repository.
The [graph construction module](src/graph_construction/) includes Python AST
extraction, API matching, clustering helpers and prompts, and the graph builder.
The curated cluster catalog is the starting point for deterministic rebuilding.
