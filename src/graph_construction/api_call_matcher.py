"""Resolve constructor and functional calls in Python syntax trees."""

from __future__ import annotations

import ast
import logging
from typing import Any

from src.graph_construction.api_loader import APIInventory

logger = logging.getLogger(__name__)


def resolve_constructor_call(
    node: ast.Call,
    imports: dict[str, str],
) -> str | None:
    func = node.func

    if isinstance(func, ast.Name):
        name = func.id
        return imports.get(name, name)

    elif isinstance(func, ast.Attribute):
        parts: list[str] = []
        cur: ast.expr = func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value

        if not isinstance(cur, ast.Name):
            return None

        parts.append(cur.id)
        parts.reverse()

        first = parts[0]
        if first in imports:
            resolved_first = imports[first]
            return ".".join([resolved_first] + parts[1:])
        else:
            return ".".join(parts)

    return None


def resolve_functional_call(
    node: ast.Call,
    api_inventory: APIInventory,
) -> str | None:
    func = node.func
    if not isinstance(func, ast.Attribute):
        return None

    method_name = func.attr
    return api_inventory.resolve_functional_name(method_name)


def extract_api_calls(
    function_source: str,
    file_imports: dict[str, str],
    api_inventory: APIInventory,
) -> list[dict[str, Any]]:
    """Find known DataPipe constructors and functional calls in source line order."""
    try:
        tree = ast.parse(function_source)
    except SyntaxError:
        return []

    known_apis = api_inventory.get_all_full_names()
    calls: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        line = getattr(node, "lineno", 0)
        api_name: str | None = None
        raw_name: str | None = None
        call_type: str | None = None

        constructor_resolved = resolve_constructor_call(node, file_imports)
        if constructor_resolved is not None:
            normalized = api_inventory.normalize(constructor_resolved)
            if normalized in known_apis:
                api_name = normalized
                raw_name = constructor_resolved
                call_type = "constructor"
            else:
                short = constructor_resolved.split(".")[-1]
                if api_inventory.is_api(short):
                    api_name = api_inventory.normalize(short)
                    raw_name = constructor_resolved
                    call_type = "constructor"

        if api_name is None:
            functional_resolved = resolve_functional_call(node, api_inventory)
            if functional_resolved is not None and functional_resolved in known_apis:
                api_name = functional_resolved

                if isinstance(node.func, ast.Attribute):
                    raw_name = node.func.attr
                call_type = "functional"

        if api_name is None:
            continue

        calls.append(
            {
                "line_offset": line,
                "raw_name": raw_name,
                "api_name": api_name,
                "call_type": call_type,
            }
        )

    calls.sort(key=lambda c: c["line_offset"])

    return calls
