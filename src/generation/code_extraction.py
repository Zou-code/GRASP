"""Extract the largest Python block from a model response."""

import re

_FENCED_PATTERN = re.compile(
    r"```(?:python|py)?\s*\n(.*?)\n```",
    re.DOTALL | re.IGNORECASE,
)

_LOOSE_FENCED_PATTERN = re.compile(
    r"```\s*\n?(.*?)\n?```",
    re.DOTALL,
)


def extract_code(raw_output: str) -> tuple[str, str]:
    if not isinstance(raw_output, str) or not raw_output.strip():
        return "", "failed"

    matches = _FENCED_PATTERN.findall(raw_output)
    if matches:
        code = max(matches, key=len)
        return code.strip(), "success"

    matches = _LOOSE_FENCED_PATTERN.findall(raw_output)
    if matches:
        code = max(matches, key=len)
        return code.strip(), "fallback"

    stripped = raw_output.strip()
    if _looks_like_code(stripped):
        return stripped, "fallback"

    return "", "failed"


def _looks_like_code(text: str) -> bool:
    if not text:
        return False

    code_keywords = ["import ", "from ", "def ", "class ", "if __name__"]
    for kw in code_keywords:
        if kw in text:
            return True

    lines = text.split("\n")
    if len(lines) >= 3:
        indented_count = sum(1 for ln in lines if ln.startswith(("    ", "\t")))
        if indented_count >= 2:
            return True

    return False
