"""Decompose requirements and resolve proposed functional clusters."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from src.llm.base import ChatMessage
from src.planning.cluster_catalog import Cluster, ClusterCatalog
from src.utils import read_text

logger = logging.getLogger(__name__)


@dataclass
class Subtask:
    index: int
    description: str
    cluster_id: str | None
    cluster_name: str = ""
    llm_cluster_label: str = ""
    resolved: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Plan:
    user_requirement: str
    subtasks: list[Subtask] = field(default_factory=list)
    model_name: str = ""
    raw_llm_response: str = ""
    prompt_used: str = ""
    system_prompt_used: str = ""

    @property
    def num_subtasks(self) -> int:
        return len(self.subtasks)

    @property
    def num_unresolved(self) -> int:
        return sum(1 for s in self.subtasks if not s.resolved)

    @property
    def cluster_id_sequence(self) -> list[str | None]:
        return [s.cluster_id for s in self.subtasks]

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_requirement": self.user_requirement,
            "model_name": self.model_name,
            "num_subtasks": self.num_subtasks,
            "num_unresolved": self.num_unresolved,
            "subtasks": [s.to_dict() for s in self.subtasks],
            "prompt_used": self.prompt_used,
            "system_prompt_used": self.system_prompt_used,
            "raw_llm_response": self.raw_llm_response,
        }


class PlanningError(Exception):
    pass


_DEFAULT_SYSTEM_PROMPT = (
    "You are an expert in PyTorch TorchData and in planning data-loading pipelines. "
    "You decompose a user's requirement into an ordered sequence of subtasks and map "
    "each subtask to exactly one functional API cluster from a given catalog. "
    "Always respond with valid JSON only, with no extra prose."
)

_DEFAULT_PROMPT_TEMPLATE = "src/planning/prompts/decompose.txt"
_DEFAULT_MAX_SUBTASKS = 20
_DEFAULT_TEMPERATURE = 0.2
_DEFAULT_MAX_TOKENS = 2048


class TaskDecomposer:
    def __init__(
        self,
        llm_client,
        catalog: ClusterCatalog,
        config: Mapping[str, Any] | None = None,
        *,
        system_prompt: str | None = None,
    ):
        self.llm_client = llm_client
        self.catalog = catalog

        cfg = config or {}
        prompt_template_path = _cfg_get(
            cfg, "prompt_template", _DEFAULT_PROMPT_TEMPLATE
        )
        self.max_subtasks = int(_cfg_get(cfg, "max_subtasks", _DEFAULT_MAX_SUBTASKS))
        self.temperature = float(_cfg_get(cfg, "temperature", _DEFAULT_TEMPERATURE))
        self.max_tokens = int(_cfg_get(cfg, "max_tokens", _DEFAULT_MAX_TOKENS))

        self.system_prompt = system_prompt or _DEFAULT_SYSTEM_PROMPT

        self.prompt_template = read_text(prompt_template_path)

    def decompose(
        self,
        user_requirement: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
        seed: int | None = None,
    ) -> Plan:
        if not user_requirement or not user_requirement.strip():
            raise ValueError("user_requirement must be a non-empty string")

        user_message = self._build_user_message(user_requirement)
        messages = [
            ChatMessage(role="system", content=self.system_prompt),
            ChatMessage(role="user", content=user_message),
        ]

        chat_kwargs: dict[str, Any] = {
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "use_cache": use_cache,
        }
        if seed is not None:
            chat_kwargs["seed"] = seed

        response = self.llm_client.chat_single(messages=messages, **chat_kwargs)
        raw = response.content or ""

        items = self._parse_llm_json(raw)
        subtasks = self._build_subtasks(items)

        plan = Plan(
            user_requirement=user_requirement,
            subtasks=subtasks,
            model_name=getattr(self.llm_client, "model_id", ""),
            raw_llm_response=raw,
            prompt_used=user_message,
            system_prompt_used=self.system_prompt,
        )

        if plan.num_unresolved:
            logger.warning(
                "Decompose produced %d/%d subtasks not aligned to any known cluster.",
                plan.num_unresolved,
                plan.num_subtasks,
            )
        return plan

    def _build_user_message(self, user_requirement: str) -> str:
        catalog_text = self.catalog.render_for_prompt()
        return (
            self.prompt_template.replace("<<CLUSTER_CATALOG>>", catalog_text)
            .replace("<<USER_REQUIREMENT>>", user_requirement.strip())
            .replace("<<MAX_SUBTASKS>>", str(self.max_subtasks))
        )

    def _build_subtasks(self, items: list[dict[str, Any]]) -> list[Subtask]:
        return resolve_subtasks(items, self.catalog, self.max_subtasks)

    @staticmethod
    def _parse_llm_json(raw: str) -> list[dict[str, Any]]:
        return parse_subtask_json(raw)


def _cfg_get(cfg: Mapping[str, Any], key: str, default: Any) -> Any:
    try:
        val = cfg.get(key, default)
    except AttributeError:
        val = getattr(cfg, key, default)
    return default if val is None else val


def _first_of(item: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in item and item[k] not in (None, ""):
            return item[k]
    return None


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


def _strip_code_fence(text: str) -> str:
    m = _FENCE_RE.search(text)
    return m.group(1) if m else text


def _try_json_loads(text: str | None) -> Any | None:
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _slice_brackets(text: str, open_ch: str, close_ch: str) -> str | None:
    start = text.find(open_ch)
    end = text.rfind(close_ch)
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return None


def parse_subtask_json(raw: str) -> list[dict[str, Any]]:
    """Accept fenced JSON, a bare array or a named list inside an object."""
    if not raw or not raw.strip():
        raise PlanningError("LLM returned empty content.")

    text = _strip_code_fence(raw).strip()

    obj = _try_json_loads(text)
    if obj is None:
        obj = _try_json_loads(_slice_brackets(text, "[", "]"))
    if obj is None:
        obj = _try_json_loads(_slice_brackets(text, "{", "}"))
    if obj is None:
        raise PlanningError(
            f"Failed to parse LLM output as JSON. First 300 chars: {raw[:300]!r}"
        )

    if isinstance(obj, dict):
        for key in ("subtasks", "plan", "steps", "tasks"):
            if isinstance(obj.get(key), list):
                return obj[key]
        raise PlanningError(
            f"Parsed a JSON object but found no subtask list. Keys: {list(obj.keys())}"
        )
    if isinstance(obj, list):
        return obj

    raise PlanningError(f"Unexpected JSON type: {type(obj)}")


def resolve_subtasks(
    items: list[dict[str, Any]],
    catalog: ClusterCatalog,
    max_subtasks: int,
) -> list[Subtask]:
    """Keep unresolved steps so they can still use Similarity Recall."""
    if len(items) > max_subtasks:
        logger.warning(
            "LLM returned %d subtasks, truncating to max_subtasks=%d.",
            len(items),
            max_subtasks,
        )
        items = items[:max_subtasks]

    subtasks: list[Subtask] = []
    for i, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            logger.warning("Skipping non-dict subtask item at position %d: %r", i, item)
            continue

        description = str(
            _first_of(item, "subtask", "description", "desc", "step") or ""
        ).strip()
        raw_id = _first_of(item, "cluster_id", "cluster", "id")
        raw_name = _first_of(item, "cluster_name", "name")

        cluster: Cluster | None = catalog.resolve(
            cluster_id=str(raw_id) if raw_id is not None else None,
            cluster_name=str(raw_name) if raw_name is not None else None,
        )

        llm_label = str(raw_id if raw_id is not None else (raw_name or "")).strip()

        if cluster is not None:
            subtasks.append(
                Subtask(
                    index=i,
                    description=description,
                    cluster_id=cluster.cluster_id,
                    cluster_name=cluster.name,
                    llm_cluster_label=llm_label,
                    resolved=True,
                )
            )
        else:
            logger.warning(
                "Subtask %d: cannot align label %r to any known cluster.", i, llm_label
            )
            subtasks.append(
                Subtask(
                    index=i,
                    description=description,
                    cluster_id=None,
                    cluster_name=str(raw_name or "").strip(),
                    llm_cluster_label=llm_label,
                    resolved=False,
                )
            )
    return subtasks
