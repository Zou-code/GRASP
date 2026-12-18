"""Refine plans with Transition Support and Orchestration Patterns."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from src.llm.base import ChatMessage
from src.planning.cluster_catalog import ClusterCatalog
from src.planning.decomposer import (
    Plan,
    _cfg_get,
    parse_subtask_json,
    resolve_subtasks,
)
from src.planning.graph_store import APIGraph
from src.utils import read_text

logger = logging.getLogger(__name__)


@dataclass
class TransitionSupport:
    position: int
    source_id: str | None
    source_name: str
    target_id: str | None
    target_name: str
    supported: bool
    probability: float = 0.0
    raw_count: int = 0
    rank: int | None = None
    strength: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OrchestrationPattern:
    cluster_id: str
    cluster_name: str
    successors: list[dict[str, Any]] = field(default_factory=list)

    predecessors: list[dict[str, Any]] = field(default_factory=list)

    is_first: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RefinedPlan:
    original_plan: Plan
    refined_plan: Plan
    transition_knowledge: list[TransitionSupport] = field(default_factory=list)
    orchestration_patterns: list[OrchestrationPattern] = field(default_factory=list)
    model_name: str = ""
    raw_llm_response: str = ""
    prompt_used: str = ""
    system_prompt_used: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "original_plan": self.original_plan.to_dict(),
            "refined_plan": self.refined_plan.to_dict(),
            "transition_knowledge": [t.to_dict() for t in self.transition_knowledge],
            "orchestration_patterns": [
                p.to_dict() for p in self.orchestration_patterns
            ],
            "prompt_used": self.prompt_used,
            "system_prompt_used": self.system_prompt_used,
            "raw_llm_response": self.raw_llm_response,
        }


_DEFAULT_SYSTEM_PROMPT = (
    "You are an expert in PyTorch TorchData and in planning data-loading pipelines. "
    "You are given a draft plan (an ordered list of subtasks, each mapped to a functional "
    "API cluster) together with knowledge mined from real-world code: how well each adjacent "
    "transition is supported, and the typical successor clusters of each cluster. "
    "You revise the plan to fix unsupported/implausible transitions and to insert genuinely "
    "missing intermediate steps. Always respond with valid JSON only, with no extra prose."
)

_DEFAULT_PROMPT_TEMPLATE = "src/planning/prompts/refine.txt"
_DEFAULT_TOP_N_NEIGHBORS = 5
_DEFAULT_TOP_N_PREDECESSORS = 5
_DEFAULT_INCLUDE_ALL_PREDECESSORS = False
_DEFAULT_STRONG_THRESHOLD = 0.25

_DEFAULT_MIN_ENDPOINT_SUPPORT = 40

_DEFAULT_SUPPRESS_SUCCESSOR_CLUSTERS = ("C19",)
_DEFAULT_MAX_SUBTASKS = 20
_DEFAULT_TEMPERATURE = 0.3
_DEFAULT_MAX_TOKENS = 2048


class PlanRefiner:
    def __init__(
        self,
        llm_client,
        graph: APIGraph,
        catalog: ClusterCatalog,
        config: Mapping[str, Any] | None = None,
        *,
        system_prompt: str | None = None,
        max_subtasks: int = _DEFAULT_MAX_SUBTASKS,
    ):
        self.llm_client = llm_client
        self.graph = graph
        self.catalog = catalog

        cfg = config or {}
        prompt_template_path = _cfg_get(
            cfg, "prompt_template", _DEFAULT_PROMPT_TEMPLATE
        )
        self.top_n_neighbors = int(
            _cfg_get(cfg, "top_n_neighbors", _DEFAULT_TOP_N_NEIGHBORS)
        )
        self.top_n_predecessors = int(
            _cfg_get(cfg, "top_n_predecessors", _DEFAULT_TOP_N_PREDECESSORS)
        )

        self.include_all_predecessors = bool(
            _cfg_get(cfg, "include_all_predecessors", _DEFAULT_INCLUDE_ALL_PREDECESSORS)
        )
        self.strong_threshold = float(
            _cfg_get(cfg, "strong_transition_threshold", _DEFAULT_STRONG_THRESHOLD)
        )

        self.min_endpoint_support = int(
            _cfg_get(cfg, "min_endpoint_support", _DEFAULT_MIN_ENDPOINT_SUPPORT)
        )

        self.suppress_successor_clusters = set(
            _cfg_get(
                cfg, "successor_suppress_clusters", _DEFAULT_SUPPRESS_SUCCESSOR_CLUSTERS
            )
            or ()
        )
        self.temperature = float(_cfg_get(cfg, "temperature", _DEFAULT_TEMPERATURE))
        self.max_tokens = int(_cfg_get(cfg, "max_tokens", _DEFAULT_MAX_TOKENS))

        self.max_subtasks = int(_cfg_get(cfg, "max_subtasks", max_subtasks))

        self.system_prompt = system_prompt or _DEFAULT_SYSTEM_PROMPT
        self.prompt_template = read_text(prompt_template_path)

    def refine(
        self,
        plan: Plan,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
        seed: int | None = None,
    ) -> RefinedPlan:
        if not plan.subtasks:
            raise ValueError("Cannot refine an empty plan (no subtasks).")

        transitions = self._build_transition_knowledge(plan)
        patterns = self._build_orchestration_patterns(plan)

        user_message = self._build_user_message(plan, transitions, patterns)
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
        items = parse_subtask_json(raw)
        refined_subtasks = resolve_subtasks(items, self.catalog, self.max_subtasks)

        refined_plan = Plan(
            user_requirement=plan.user_requirement,
            subtasks=refined_subtasks,
            model_name=getattr(self.llm_client, "model_id", ""),
            raw_llm_response=raw,
            prompt_used=user_message,
            system_prompt_used=self.system_prompt,
        )

        if refined_plan.num_unresolved:
            logger.warning(
                "Refined plan has %d/%d subtasks not aligned to any known cluster.",
                refined_plan.num_unresolved,
                refined_plan.num_subtasks,
            )

        return RefinedPlan(
            original_plan=plan,
            refined_plan=refined_plan,
            transition_knowledge=transitions,
            orchestration_patterns=patterns,
            model_name=getattr(self.llm_client, "model_id", ""),
            raw_llm_response=raw,
            prompt_used=user_message,
            system_prompt_used=self.system_prompt,
        )

    def _build_transition_knowledge(self, plan: Plan) -> list[TransitionSupport]:
        """Distinguish missing transitions from sparse evidence at either endpoint."""
        result: list[TransitionSupport] = []
        subs = plan.subtasks
        for i in range(len(subs) - 1):
            src, tgt = subs[i], subs[i + 1]
            sid, tid = src.cluster_id, tgt.cluster_id

            if not sid or not tid:
                result.append(
                    TransitionSupport(
                        position=i + 1,
                        source_id=sid,
                        source_name=src.cluster_name,
                        target_id=tid,
                        target_name=tgt.cluster_name,
                        supported=False,
                        strength="unknown",
                    )
                )
                continue

            edge = self.graph.edge(sid, tid)
            if edge is None:
                src_support = self.graph.total_transitions(sid)
                tgt_support = self.graph.incoming_total(tid)
                if min(src_support, tgt_support) < self.min_endpoint_support:
                    strength = "insufficient_data"
                else:
                    strength = "unsupported"
                result.append(
                    TransitionSupport(
                        position=i + 1,
                        source_id=sid,
                        source_name=src.cluster_name,
                        target_id=tid,
                        target_name=tgt.cluster_name,
                        supported=False,
                        strength=strength,
                    )
                )
            else:
                p = float(edge.get("probability", 0.0))
                strength = "strong" if p >= self.strong_threshold else "supported"
                result.append(
                    TransitionSupport(
                        position=i + 1,
                        source_id=sid,
                        source_name=src.cluster_name,
                        target_id=tid,
                        target_name=tgt.cluster_name,
                        supported=True,
                        probability=round(p, 4),
                        raw_count=int(edge.get("raw_count", 0)),
                        rank=self.graph.successor_rank(sid, tid),
                        strength=strength,
                    )
                )
        return result

    def _build_orchestration_patterns(self, plan: Plan) -> list[OrchestrationPattern]:
        """Collect likely predecessor and successor clusters for each step."""
        subs = plan.subtasks

        next_in_plan: dict[str, set] = {}
        prev_in_plan: dict[str, set] = {}
        for i in range(len(subs) - 1):
            sid, tid = subs[i].cluster_id, subs[i + 1].cluster_id
            if sid and tid:
                next_in_plan.setdefault(sid, set()).add(tid)
                prev_in_plan.setdefault(tid, set()).add(sid)

        first_cid = next((s.cluster_id for s in subs if s.cluster_id), None)

        patterns: list[OrchestrationPattern] = []
        seen: set = set()
        for sub in subs:
            cid = sub.cluster_id
            if not cid or cid in seen:
                continue
            seen.add(cid)

            succ_edges = self.graph.successors(
                cid, top_n=self.top_n_neighbors + len(self.suppress_successor_clusters)
            )
            successors = [
                {
                    "cluster_id": e["target"],
                    "cluster_name": self.graph.name_of(e["target"]),
                    "probability": round(float(e.get("probability", 0.0)), 4),
                    "raw_count": int(e.get("raw_count", 0)),
                    "in_plan_next": e["target"] in next_in_plan.get(cid, set()),
                }
                for e in succ_edges
                if e["target"] not in self.suppress_successor_clusters
            ][: self.top_n_neighbors]

            pred_edges = self.graph.predecessors(cid, top_n=self.top_n_predecessors)
            in_total = self.graph.incoming_total(cid) or 1
            predecessors = [
                {
                    "cluster_id": e["source"],
                    "cluster_name": self.graph.name_of(e["source"]),
                    "probability": round(int(e.get("raw_count", 0)) / in_total, 4),
                    "raw_count": int(e.get("raw_count", 0)),
                    "in_plan_prev": e["source"] in prev_in_plan.get(cid, set()),
                }
                for e in pred_edges
            ]

            patterns.append(
                OrchestrationPattern(
                    cluster_id=cid,
                    cluster_name=sub.cluster_name or self.graph.name_of(cid),
                    successors=successors,
                    predecessors=predecessors,
                    is_first=(cid == first_cid),
                )
            )
        return patterns

    def _build_user_message(
        self,
        plan: Plan,
        transitions: list[TransitionSupport],
        patterns: list[OrchestrationPattern],
    ) -> str:
        return (
            self.prompt_template.replace(
                "<<USER_REQUIREMENT>>", plan.user_requirement.strip()
            )
            .replace("<<CURRENT_PLAN>>", _render_current_plan(plan))
            .replace(
                "<<TRANSITION_KNOWLEDGE>>", _render_transition_knowledge(transitions)
            )
            .replace(
                "<<ORCHESTRATION_PATTERNS>>",
                _render_orchestration_patterns(patterns, self.include_all_predecessors),
            )
            .replace("<<CLUSTER_CATALOG>>", self.catalog.render_for_prompt())
            .replace("<<MAX_SUBTASKS>>", str(self.max_subtasks))
        )


def _render_current_plan(plan: Plan) -> str:
    lines: list[str] = []
    for s in plan.subtasks:
        cid = s.cluster_id or "??"
        lines.append(f"{s.index}. [{cid} | {s.cluster_name}] {s.description}")
    return "\n".join(lines)


def _render_transition_knowledge(transitions: list[TransitionSupport]) -> str:
    if not transitions:
        return "(no adjacent pairs)"
    lines: list[str] = []
    for t in transitions:
        head = (
            f"- Step {t.position}->{t.position + 1}: "
            f"[{t.source_id or '??'} {t.source_name}] -> [{t.target_id or '??'} {t.target_name}]"
        )
        if t.strength == "unknown":
            body = "    UNKNOWN: a cluster is unassigned, cannot check the graph."
        elif t.strength == "insufficient_data":
            body = (
                "    INSUFFICIENT DATA: one of these clusters is rarely observed in the corpus, "
                "so the absence of a graph edge here is NOT meaningful. Do NOT reorder, remove, "
                "or insert steps based on this pair."
            )
        elif not t.supported:
            body = (
                "    UNSUPPORTED: both clusters are well-observed in real code, yet this direct "
                "transition is rare/unseen (no graph edge) — a real signal. Consider whether an "
                "intermediate step is missing or a cluster is mis-assigned. Do NOT, however, "
                "delete or reorder a step the user requirement explicitly asks for."
            )
        else:
            rank_txt = f", rank #{t.rank} among its successors" if t.rank else ""
            body = (
                f"    {t.strength.upper()}: P(next | prev) = {t.probability} "
                f"(observed {t.raw_count} times){rank_txt}."
            )
        lines.append(head + "\n" + body)
    return "\n".join(lines)


def _render_orchestration_patterns(
    patterns: list[OrchestrationPattern],
    include_all_predecessors: bool = False,
) -> str:
    if not patterns:
        return "(no clusters to analyze)"
    lines: list[str] = []
    for p in patterns:
        header = f"- [{p.cluster_id} | {p.cluster_name}]"
        if p.is_first:
            header += "   <-- FIRST step of the current plan"
        lines.append(header)

        if p.is_first or include_all_predecessors:
            if p.predecessors:
                lines.append("    typically PRECEDED BY (in real code):")
                for s in p.predecessors:
                    flag = (
                        "  <-- already the previous step in the plan"
                        if s["in_plan_prev"]
                        else ""
                    )
                    lines.append(
                        f"      {s['cluster_id']} {s['cluster_name']} "
                        f"(p={s['probability']}, n={s['raw_count']}){flag}"
                    )
                if p.is_first:
                    lines.append(
                        "      => If a necessary earlier action is among these predecessors, "
                        "the plan is likely MISSING a leading step; consider prepending it."
                    )
            elif p.is_first:
                lines.append(
                    "    (no recorded predecessors — a natural pipeline starting point)"
                )

        if p.successors:
            lines.append("    typically FOLLOWED BY:")
            for s in p.successors:
                flag = (
                    "  <-- already the next step in the plan"
                    if s["in_plan_next"]
                    else ""
                )
                lines.append(
                    f"      {s['cluster_id']} {s['cluster_name']} "
                    f"(p={s['probability']}, n={s['raw_count']}){flag}"
                )
        else:
            lines.append("    (no recorded successors)")
    return "\n".join(lines)
