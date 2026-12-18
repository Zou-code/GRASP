"""Plan, retrieve and generate a TorchData solution for a single requirement."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAIError

from src.generation.code_generator import CodeGenerator
from src.llm.client import ChatClient, EmbeddingClient
from src.planning.cluster_catalog import ClusterCatalog
from src.planning.decomposer import PlanningError, TaskDecomposer
from src.planning.graph_store import APIGraph
from src.planning.plan_refiner import PlanRefiner
from src.retrieval.api_retriever import APIRetriever, load_api_usage_prior
from src.retrieval.doc_store import ApiDocStore
from src.utils import ROOT, config, resolve_path, save_json


def run(query, chat, embeddings, output, *, skeleton="", stop_after="generation"):
    """Run the method with injected clients and keep each completed stage on disk."""
    cfg = config()
    planning = cfg["planning"]
    retrieval = cfg["retrieval"]
    catalog = ClusterCatalog.from_file(planning["cluster_catalog"])
    graph = APIGraph.from_file(planning["graph_file"])
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {output}")
    print("[1/4] Initial task planning")
    planner = TaskDecomposer(chat, catalog, planning["initial_decompose"])
    initial = planner.decompose(query)
    save_json(output / "initial_plan.json", initial.to_dict())

    print("[2/4] Graph-guided plan refinement")
    refiner = PlanRefiner(
        chat,
        graph,
        catalog,
        planning["plan_refinement"],
        max_subtasks=planner.max_subtasks,
    )
    refinement = refiner.refine(initial)
    plan = refinement.refined_plan
    if not plan.subtasks or any(not step.description for step in plan.subtasks):
        raise PlanningError("The refined plan must contain nonempty subtasks.")
    save_json(output / "refined_plan.json", plan.to_dict())
    save_json(
        output / "graph_evidence.json",
        {
            "transition_support": [
                item.to_dict() for item in refinement.transition_knowledge
            ],
            "orchestration_patterns": [
                item.to_dict() for item in refinement.orchestration_patterns
            ],
        },
    )
    if stop_after == "planning":
        return

    print("[3/4] Similarity Recall, Cluster Recall and API ranking")
    docs = ApiDocStore(
        retrieval["inventory_file"],
        embeddings,
        exclude_map_datapipes=retrieval["exclude_map_datapipes"],
    )
    prior = retrieval["usage_prior"]
    freq = (
        load_api_usage_prior(resolve_path(prior["sequences_file"]))
        if prior["enabled"]
        else {}
    )
    retriever = APIRetriever(docs, catalog, graph, retrieval, api_freq=freq)
    retrieved = retriever.retrieve_for_plan([step.to_dict() for step in plan.subtasks])
    save_json(output / "retrieved_apis.json", [step.to_dict() for step in retrieved])
    if stop_after == "retrieval":
        return

    print("[4/4] Code generation")
    generator = CodeGenerator(cfg["generation"], chat, docs.docs)
    code = generator.generate(query, retrieved, skeleton)
    (output / "generated_code.py").write_text(code + "\n", encoding="utf-8")
    print(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query", required=True, help="Natural language task description."
    )
    parser.add_argument(
        "--model",
        choices=["deepseek-v3.2", "gpt-4o", "glm-4.7"],
        default="deepseek-v3.2",
    )
    parser.add_argument(
        "--skeleton", type=Path, help="Optional Python function skeleton."
    )
    parser.add_argument(
        "--stop-after",
        choices=["planning", "retrieval", "generation"],
        default="generation",
    )
    parser.add_argument("--output", type=Path, help="A new directory for this run.")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    try:
        skeleton = (
            args.skeleton.read_text(encoding="utf-8-sig") if args.skeleton else ""
        )
        chat = ChatClient(config(f"configs/model/{args.model}.yaml"))
        embeddings = (
            None
            if args.stop_after == "planning"
            else EmbeddingClient(config("configs/embedding.yaml"))
        )
        output = args.output or ROOT / "outputs" / datetime.now(timezone.utc).strftime(
            "%Y%m%d-%H%M%S-%f"
        )
        run(
            args.query,
            chat,
            embeddings,
            output,
            skeleton=skeleton,
            stop_after=args.stop_after,
        )
    except (OSError, ValueError, PlanningError, OpenAIError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
