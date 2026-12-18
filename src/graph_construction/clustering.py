"""Utilities for drafting, validating and describing API clusters."""

from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.llm.client import ChatClient
from src.utils import read_text

logger = logging.getLogger(__name__)


@dataclass
class APIRecord:
    api_name: str
    description: str
    parameters: str
    returns: str


def load_apis_for_clustering(inventory_csv_path: Path) -> list[APIRecord]:
    df = pd.read_csv(inventory_csv_path)

    def safe_str(v: Any) -> str:
        if pd.isna(v):
            return ""
        return str(v).strip()

    records = []
    for _, row in df.iterrows():
        records.append(
            APIRecord(
                api_name=safe_str(row["api_name"]),
                description=safe_str(row["api_description"]),
                parameters=safe_str(row["api_parameters"]),
                returns=safe_str(row["api_return"]),
            )
        )

    records.sort(key=_module_path_sort_key)

    logger.info(f"Loaded {len(records)} APIs from {inventory_csv_path}")
    return records


def _module_path_sort_key(rec: APIRecord) -> tuple[int, str]:
    name = rec.api_name
    if name.startswith("torchdata.datapipes.iter."):
        return (0, name)
    elif name.startswith("torchdata.datapipes.map."):
        return (1, name)
    elif name.startswith("torchdata.datapipes."):
        return (2, name)
    elif name.startswith("torchdata.dataloader2."):
        return (3, name)
    else:
        return (4, name)


def format_apis_for_prompt(records: list[APIRecord]) -> str:
    arr = [
        {
            "api_name": r.api_name,
            "description": r.description,
            "parameters": r.parameters,
            "returns": r.returns,
        }
        for r in records
    ]
    return json.dumps(arr, ensure_ascii=False, indent=2)


def load_prompt_template(template_path: Path) -> str:
    return read_text(template_path)


def fill_prompt_template(template: str, **kwargs: Any) -> str:
    result = template
    for key, value in kwargs.items():
        placeholder = "{" + key + "}"
        result = result.replace(placeholder, str(value))
    return result


def call_llm_with_json_output(
    client: ChatClient,
    prompt: str,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    messages = [{"role": "user", "content": prompt}]
    last_raw_output: str | None = None

    for attempt in range(max_retries + 1):
        use_cache = attempt == 0
        actual_temp = temperature if attempt == 0 else min(temperature + 0.3, 1.0)

        response = client.chat_single(
            messages=messages,
            temperature=actual_temp,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            use_cache=use_cache,
        )

        last_raw_output = response.content
        try:
            parsed = json.loads(last_raw_output)
            logger.info(
                f"LLM output parsed successfully on attempt {attempt + 1} "
                f"(tokens: in={response.input_tokens}, out={response.output_tokens})"
            )

            if response.finish_reason == "length":
                logger.warning(
                    "LLM output finish_reason=length, meaning it hit max_tokens. "
                    "Output may be truncated. Consider raising max_tokens."
                )
            return parsed
        except json.JSONDecodeError as e:
            logger.warning(
                f"Attempt {attempt + 1}: JSON parse failed: {e}. "
                f"Output preview: {last_raw_output[:200]}..."
            )
            continue

    raise ValueError(
        f"LLM output could not be parsed as JSON after {max_retries + 1} attempts. "
        f"Last raw output: {last_raw_output[:500] if last_raw_output else 'None'}"
    )


def validate_clustering_completeness(
    clustering: dict[str, Any],
    expected_apis: set[str],
) -> list[str]:
    issues: list[str] = []

    if "clusters" not in clustering:
        issues.append("Missing 'clusters' key in clustering output")
        return issues

    seen_apis: dict[str, str] = {}

    for cluster in clustering["clusters"]:
        cid = cluster.get("cluster_id", "<unknown>")
        members = cluster.get("members", [])

        if not members:
            issues.append(f"Cluster {cid} has no members")
            continue

        for member in members:
            api_name = member.get("api_name", "")
            if not api_name:
                issues.append(f"Cluster {cid} has a member without api_name")
                continue

            if api_name not in expected_apis:
                issues.append(
                    f"Cluster {cid} contains '{api_name}' which is not in the expected API set"
                )

            if api_name in seen_apis:
                issues.append(
                    f"API '{api_name}' appears in both {seen_apis[api_name]} and {cid}"
                )
            else:
                seen_apis[api_name] = cid

    missing = expected_apis - set(seen_apis.keys())
    for api in sorted(missing):
        issues.append(f"API '{api}' is missing from clustering")

    return issues


def parse_embedding_column(embedding_str: str) -> np.ndarray | None:
    if not isinstance(embedding_str, str) or not embedding_str.strip():
        return None
    try:
        return np.array(json.loads(embedding_str), dtype=np.float32)
    except (json.JSONDecodeError, TypeError):
        try:
            return np.array(ast.literal_eval(embedding_str), dtype=np.float32)
        except (ValueError, SyntaxError):
            return None


def load_embeddings_from_inventory(
    inventory_csv_path: Path,
) -> dict[str, np.ndarray]:
    df = pd.read_csv(inventory_csv_path)
    embeddings: dict[str, np.ndarray] = {}
    skipped = 0

    for _, row in df.iterrows():
        api_name = str(row["api_name"])
        emb = parse_embedding_column(row.get("embedding", ""))
        if emb is None:
            skipped += 1
            continue
        embeddings[api_name] = emb

    logger.info(
        f"Loaded embeddings for {len(embeddings)} APIs "
        f"(skipped {skipped} with invalid embeddings)"
    )
    return embeddings


def compute_top_k_similar(
    embeddings: dict[str, np.ndarray],
    target_api: str,
    k: int = 5,
) -> list[tuple[str, float]]:
    if target_api not in embeddings:
        return []

    target_vec = embeddings[target_api]
    target_norm = np.linalg.norm(target_vec)
    if target_norm < 1e-9:
        return []

    sims: list[tuple[str, float]] = []
    for name, vec in embeddings.items():
        if name == target_api:
            continue
        v_norm = np.linalg.norm(vec)
        if v_norm < 1e-9:
            continue
        cos_sim = float(np.dot(target_vec, vec) / (target_norm * v_norm))
        sims.append((name, cos_sim))

    sims.sort(key=lambda x: -x[1])
    return sims[:k]


def split_apis_into_batches(
    records: list[APIRecord],
    num_batches: int = 3,
) -> list[list[APIRecord]]:
    if num_batches <= 0:
        raise ValueError(f"num_batches must be positive, got {num_batches}")

    if len(records) == 0:
        return [[] for _ in range(num_batches)]

    base_size = len(records) // num_batches
    remainder = len(records) % num_batches

    batches: list[list[APIRecord]] = []
    start = 0
    for i in range(num_batches):
        size = base_size + (1 if i < remainder else 0)
        batches.append(records[start : start + size])
        start += size

    return batches


def format_existing_clusters_for_prompt(
    clusters: list[dict[str, Any]],
) -> str:
    simplified = []
    for cluster in clusters:
        simplified.append(
            {
                "cluster_id": cluster.get("cluster_id", ""),
                "name": cluster.get("name", ""),
                "rationale": cluster.get("rationale", ""),
                "current_members": [
                    m.get("api_name", "") if isinstance(m, dict) else str(m)
                    for m in cluster.get("members", [])
                ],
            }
        )
    return json.dumps(simplified, ensure_ascii=False, indent=2)


def parse_cluster_id_number(cluster_id: str) -> int:
    if not isinstance(cluster_id, str) or not cluster_id.startswith("C"):
        return 0
    try:
        return int(cluster_id[1:])
    except ValueError:
        return 0


def format_cluster_id(number: int) -> str:
    return f"C{number:02d}"


def get_next_cluster_id_number(clusters: list[dict[str, Any]]) -> int:
    if not clusters:
        return 1
    max_id = 0
    for cluster in clusters:
        n = parse_cluster_id_number(cluster.get("cluster_id", ""))
        max_id = max(max_id, n)
    return max_id + 1


def merge_batch_assignments_into_clusters(
    existing_clusters: list[dict[str, Any]],
    batch_assignments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    import copy

    merged = copy.deepcopy(existing_clusters)

    cluster_by_id: dict[str, dict[str, Any]] = {
        c.get("cluster_id", ""): c for c in merged
    }

    for assignment in batch_assignments:
        api_name = assignment.get("api_name", "")
        action = assignment.get("action", "assign")
        cluster_id = assignment.get("cluster_id", "")
        confidence = assignment.get("confidence", "high")
        reasoning = assignment.get("reasoning", "")

        if not api_name or not cluster_id:
            logger.warning(
                f"Skipping invalid assignment with missing fields: {assignment}"
            )
            continue

        if action == "create" and cluster_id not in cluster_by_id:
            new_cluster_info = assignment.get("new_cluster", {})
            new_cluster = {
                "cluster_id": cluster_id,
                "name": new_cluster_info.get("name", "<unnamed>"),
                "rationale": new_cluster_info.get("rationale", ""),
                "members": [],
            }
            merged.append(new_cluster)
            cluster_by_id[cluster_id] = new_cluster

        target_cluster = cluster_by_id.get(cluster_id)
        if target_cluster is None:
            logger.warning(
                f"API '{api_name}' assigned to non-existent cluster '{cluster_id}'. "
                f"Skipping."
            )
            continue

        member_entry = {
            "api_name": api_name,
            "confidence": confidence,
        }
        if reasoning:
            member_entry["note"] = reasoning
        target_cluster["members"].append(member_entry)

    return merged


def validate_batch_assignments(
    batch_assignments: list[dict[str, Any]],
    expected_new_apis: set[str],
    valid_existing_cluster_ids: set[str],
) -> list[str]:
    issues: list[str] = []
    seen_apis: set[str] = set()

    batch_created_ids: set[str] = set()
    for assignment in batch_assignments:
        if assignment.get("action") == "create":
            cid = assignment.get("cluster_id", "")
            if cid:
                batch_created_ids.add(cid)

    all_valid_ids = valid_existing_cluster_ids | batch_created_ids

    for i, assignment in enumerate(batch_assignments):
        api_name = assignment.get("api_name", "")
        action = assignment.get("action", "")
        cluster_id = assignment.get("cluster_id", "")

        if not api_name:
            issues.append(f"Assignment #{i} has no api_name")
            continue

        if api_name in seen_apis:
            issues.append(f"API '{api_name}' has duplicate assignments")
            continue
        seen_apis.add(api_name)

        if api_name not in expected_new_apis:
            issues.append(
                f"API '{api_name}' is in assignments but not in the expected new API list "
                f"(possible LLM hallucination)"
            )

        if action == "assign":
            if cluster_id not in all_valid_ids:
                issues.append(
                    f"API '{api_name}' assigned to cluster '{cluster_id}' "
                    f"which does not exist (neither in existing clusters nor created in this batch)"
                )
        elif action == "create":
            if not cluster_id:
                issues.append(f"API '{api_name}' has 'create' action but no cluster_id")
        else:
            issues.append(
                f"API '{api_name}' has invalid action '{action}' "
                f"(expected 'assign' or 'create')"
            )

    missing = expected_new_apis - seen_apis
    for api in sorted(missing):
        issues.append(f"API '{api}' is missing from assignments")

    return issues


def build_cluster_for_description(
    cluster: dict[str, Any],
    api_records_by_name: dict[str, APIRecord],
) -> str:
    members_with_details = []
    for member in cluster.get("members", []):
        api_name = member.get("api_name", "")
        record = api_records_by_name.get(api_name)
        if record is None:
            logger.warning(
                f"API '{api_name}' not found in inventory; skipping in cluster description"
            )
            continue
        members_with_details.append(
            {
                "api_name": record.api_name,
                "description": record.description,
                "parameters": record.parameters,
                "returns": record.returns,
            }
        )

    cluster_for_prompt = {
        "cluster_id": cluster.get("cluster_id", ""),
        "num_members": len(members_with_details),
        "members": members_with_details,
    }
    return json.dumps(cluster_for_prompt, ensure_ascii=False, indent=2)


def validate_cluster_description(
    description: dict[str, Any],
    expected_cluster_id: str,
    valid_member_api_names: set[str],
) -> list[str]:
    issues: list[str] = []

    cid = description.get("cluster_id", "")
    if cid != expected_cluster_id:
        issues.append(
            f"cluster_id mismatch: expected '{expected_cluster_id}', got '{cid}'"
        )

    for required_field in ("name", "short_description", "long_description"):
        val = description.get(required_field, "")
        if not isinstance(val, str) or not val.strip():
            issues.append(f"Missing or empty field: {required_field}")

    rep_api = description.get("representative_api", "")
    if not rep_api:
        issues.append("Missing representative_api")
    elif rep_api not in valid_member_api_names:
        issues.append(f"representative_api '{rep_api}' is not a member of this cluster")

    keywords = description.get("keywords", [])
    if not isinstance(keywords, list) or len(keywords) == 0:
        issues.append("keywords field is missing or empty")

    return issues


def build_api_records_index(records: list[APIRecord]) -> dict[str, APIRecord]:
    return {r.api_name: r for r in records}
