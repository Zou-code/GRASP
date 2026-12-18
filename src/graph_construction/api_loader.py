"""Index fully qualified names and DataPipe functional aliases."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.utils import read_json, resolve_path

logger = logging.getLogger(__name__)


class APIInventory:
    def __init__(
        self,
        csv_path: str | Path,
        functional_name_map_path: str | Path | None = None,
    ):
        abs_path = resolve_path(csv_path)
        logger.info(f"Loading API inventory from {abs_path}")
        self.df: pd.DataFrame = pd.read_csv(abs_path)
        logger.info(f"Loaded {len(self.df)} APIs")

        self._full_names: set[str] = set(self.df["api_name"].tolist())
        self._short_to_full: dict[str, str] = {}
        for full_name in self._full_names:
            short_name = full_name.split(".")[-1]
            if short_name not in self._short_to_full:
                self._short_to_full[short_name] = full_name

        self._functional_to_full: dict[str, str] = {}
        if functional_name_map_path is not None:
            self._load_functional_name_map(functional_name_map_path)

    def _load_functional_name_map(
        self,
        map_path: str | Path,
    ) -> None:
        abs_path = resolve_path(map_path)
        if not Path(abs_path).exists():
            logger.warning(
                f"Functional name map not found at {abs_path}. "
                f"Method chain calls (dp.map(), dp.batch(), etc.) will NOT be recognized. "
                f"Please run scripts/00_build_functional_name_map.py to generate it."
            )
            return

        raw_map: dict[str, str] = read_json(abs_path)

        for func_name, full_class_name in raw_map.items():
            if full_class_name in self._full_names:
                self._functional_to_full[func_name] = full_class_name

        skipped = len(raw_map) - len(self._functional_to_full)
        logger.info(
            f"Loaded functional name map: {len(self._functional_to_full)} entries "
            f"(skipped {skipped} entries whose target class is not in inventory)"
        )

    def get_all_full_names(self) -> set[str]:
        return self._full_names

    def get_all_short_names(self) -> set[str]:
        return set(self._short_to_full.keys())

    def short_to_full(self, short_name: str) -> str:
        return self._short_to_full.get(short_name, short_name)

    def is_api(self, name: str) -> bool:
        return name in self._full_names or name in self._short_to_full

    def normalize(self, name: str) -> str:
        if name in self._full_names:
            return name
        if name in self._short_to_full:
            return self._short_to_full[name]
        return name

    def resolve_functional_name(self, functional_name: str) -> str | None:
        return self._functional_to_full.get(functional_name)

    def __len__(self) -> int:
        return len(self.df)
