"""Offline integration checks with scripted model responses. No generated code runs."""

import ast
import json
import tempfile
import unittest
from pathlib import Path

from run_grasp import run
from scripts.build_graph import build_graph
from src.graph_construction.api_call_matcher import extract_api_calls
from src.graph_construction.api_loader import APIInventory
from src.graph_construction.function_extractor import extract_functions_from_source
from src.llm.base import ChatResponse
from src.utils import ROOT, config, read_json, read_text

STEPS = [
    {"cluster_id": "C19", "subtask": "Wrap the input iterable."},
    {"cluster_id": "C18", "subtask": "Shuffle items."},
    {"cluster_id": "C03", "subtask": "Batch items."},
]


class ScriptedChat:
    model_id = "offline-fixture"

    def __init__(self):
        self.responses = iter(
            [
                json.dumps(STEPS[1:]),
                json.dumps(STEPS),
                "```python\ndef make_batches(items):\n    pass\n```",
            ]
        )
        self.calls = []

    def chat_single(self, messages, **options):
        self.calls.append(messages)
        return ChatResponse(next(self.responses), "stop", 0, 0)


class FixedVectors:
    model_id = "offline-fixture"

    def embed(self, texts, **options):
        return [[1.0, float(i)] for i in range(len(texts))]

    def embed_single(self, text):
        return [1.0, 0.0]


class PipelineTest(unittest.TestCase):
    def test_graph(self):
        cfg = config()
        graph = build_graph(cfg)
        self.assertEqual(graph, read_json(cfg["planning"]["graph_file"]))
        self.assertEqual(graph["sequence_stats"]["num_sequences_used"], 986)
        self.assertEqual(graph["num_edges"], 76)

    def test_extract(self):
        inventory = APIInventory(
            "data/API_inventory_v0.6.csv", "data/functional_name_map.json"
        )
        (func,) = extract_functions_from_source(
            "from torchdata.datapipes.iter import IterableWrapper\n"
            "def pipeline(data):\n    dp = IterableWrapper(data)\n    return dp.batch(4)\n"
        )
        calls = extract_api_calls(func.source_code, func.file_imports, inventory)
        self.assertEqual(
            [c["api_name"].split(".")[-1] for c in calls],
            ["IterableWrapper", "Batcher"],
        )

    def test_pipeline(self):
        chat = ScriptedChat()
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp) / "run"
            run(
                read_text("examples/query.txt"),
                chat,
                FixedVectors(),
                folder,
                skeleton=read_text("examples/skeleton.py"),
            )
            self.assertEqual(len(chat.calls), 3)
            self.assertEqual(read_json(folder / "initial_plan.json")["num_subtasks"], 2)
            self.assertEqual(read_json(folder / "refined_plan.json")["num_subtasks"], 3)
            self.assertTrue(
                read_json(folder / "graph_evidence.json")["transition_support"]
            )
            steps = read_json(folder / "retrieved_apis.json")
            self.assertEqual([s["cluster_id"] for s in steps], ["C19", "C18", "C03"])
            for step in steps:
                self.assertTrue(1 <= len(step["candidates"]) <= 10)
                scores = [c["final_score"] for c in step["candidates"]]
                self.assertEqual(scores, sorted(scores, reverse=True))
            prompt = chat.calls[-1][-1]["content"]
            self.assertIn("def make_batches(items)", prompt)
            self.assertIn("signature:", prompt)
            self.assertNotIn("<<", prompt)
            ast.parse(read_text(folder / "generated_code.py"))
            with self.assertRaises(FileExistsError):
                run("do not overwrite", chat, None, folder)

    def test_planning_needs_no_embeddings(self):
        chat = ScriptedChat()
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            run(
                "Shuffle and batch items.",
                chat,
                None,
                Path(tmp) / "run",
                stop_after="planning",
            )
            self.assertEqual(len(chat.calls), 2)


if __name__ == "__main__":
    unittest.main()
