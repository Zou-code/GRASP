"""Extract functions and imports without executing the source."""

import ast
import hashlib
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ExtractedFunction:
    function_name: str
    qualified_name: str
    start_line: int
    end_line: int
    source_code: str
    source_hash: str
    file_imports: dict[str, str] = field(default_factory=dict)


def normalize_source_for_hashing(source: str) -> str:
    source = source.replace("\r\n", "\n").replace("\r", "\n")

    lines = []
    for line in source.split("\n"):
        line = line.rstrip()
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def compute_source_hash(source: str) -> str:
    normalized = normalize_source_for_hashing(source)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_imports(tree: ast.Module) -> dict[str, str]:
    imports: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                local_name = alias.asname or alias.name
                full_name = f"{module}.{alias.name}" if module else alias.name
                imports[local_name] = full_name

        elif isinstance(node, ast.Import):
            for alias in node.names:
                local_name = alias.asname or alias.name
                imports[local_name] = alias.name

    return imports


def extract_functions_from_source(
    source_code: str,
    file_path: str = "<unknown>",
) -> list[ExtractedFunction]:
    try:
        tree = ast.parse(source_code)
    except SyntaxError as e:
        logger.debug(f"Failed to parse {file_path}: {e}")
        return []

    file_imports = extract_imports(tree)
    source_lines = source_code.splitlines(keepends=True)

    results: list[ExtractedFunction] = []

    def visit_node(node: ast.AST, class_prefix: str = "") -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualified_name = (
                f"{class_prefix}.{node.name}" if class_prefix else node.name
            )
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            if start is None or end is None:
                return
            func_source = "".join(source_lines[start - 1 : end])

            results.append(
                ExtractedFunction(
                    function_name=node.name,
                    qualified_name=qualified_name,
                    start_line=start,
                    end_line=end,
                    source_code=func_source,
                    source_hash=compute_source_hash(func_source),
                    file_imports=file_imports,
                )
            )

        elif isinstance(node, ast.ClassDef):
            class_name = node.name
            new_prefix = f"{class_prefix}.{class_name}" if class_prefix else class_name
            for child in node.body:
                visit_node(child, new_prefix)

    for node in tree.body:
        visit_node(node)

    return results
