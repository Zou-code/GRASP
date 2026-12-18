"""Render the refined plan with candidate documentation and request one solution."""

from collections.abc import Mapping
from typing import Any

from src.generation.code_extraction import extract_code
from src.utils import read_text

_DEFAULT_SYSTEM_PROMPT = (
    "You are an expert Python developer specialized in the PyTorch TorchData library. "
    "Given a task, a step-by-step plan and candidate APIs, write a correct, complete "
    "solution. Respond with a single ```python fenced code block and nothing else."
)


class CodeGenerator:
    def __init__(self, config, client, docs):
        self.config = config
        self.client = client
        self.doc_map = {doc["api_name"]: doc for doc in docs}
        self.include_signatures = config["include_api_signatures"]
        self.include_examples = config["include_api_examples"]

    def generate(self, query, retrieved, skeleton=""):
        steps = [
            {
                "index": step.index,
                "subtask": step.description,
                "cluster_name": step.cluster_name,
                "apis": [api.to_dict() for api in step.candidates],
            }
            for step in retrieved
        ]
        block = f"```python\n{skeleton}\n```" if skeleton else "(no skeleton provided)"
        prompt = (
            read_text(self.config["prompt_template"])
            .replace("<<TASK_DESCRIPTION>>", query.strip())
            .replace("<<CODE_PROMPT>>", block)
            .replace("<<PLAN_WITH_APIS>>", self._render_plan_with_apis(steps))
        )
        response = self.client.chat_single(
            messages=[
                {"role": "system", "content": _DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config["temperature"],
            top_p=self.config["top_p"],
            max_tokens=self.config["max_tokens"],
            seed=1000 if self.config["temperature"] > 0 else None,
        )
        code, status = extract_code(response.content)
        if status == "failed" or not code:
            raise ValueError("The model response did not contain Python code.")
        return code

    def _render_plan_with_apis(self, plan_with_apis: list[Mapping[str, Any]]) -> str:
        blocks: list[str] = []
        for st in plan_with_apis:
            idx = st.get("index", "?")
            desc = str(st.get("subtask", "") or "").strip()
            cname = str(st.get("cluster_name", "") or "").strip()
            head = f"### Step {idx}: {desc}"
            if cname:
                head += f"  (functional cluster: {cname})"
            lines = [head, "Candidate APIs:"]
            apis = st.get("apis", []) or []
            if not apis:
                lines.append("- (no candidate API retrieved)")
            for a in apis:
                short = a.get("short_name") or (a.get("api_name", "").split(".")[-1])
                adesc = str(a.get("description", "") or "").strip()
                lines.append(f"- {short}: {adesc}" if adesc else f"- {short}")
                extra = (
                    self.doc_map.get(a.get("api_name", ""), {}) if self.doc_map else {}
                )
                if self.include_signatures and extra.get("signature"):
                    lines.append(f"    signature: {extra['signature']}")
                if self.include_examples and extra.get("example"):
                    ex = extra["example"].replace("\n", "\n      ")
                    lines.append(f"    example:\n      {ex}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
