"""Resolve bundled files independently of the caller's working directory."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path):
    return (ROOT / path).resolve()


def read_text(path):
    return resolve_path(path).read_text(encoding="utf-8-sig")


def read_json(path):
    return json.loads(read_text(path))


def config(path="configs/grasp.yaml"):
    return yaml.safe_load(read_text(path))


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
