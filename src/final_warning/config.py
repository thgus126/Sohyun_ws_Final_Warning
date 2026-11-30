"""Project configuration loading with explicit absolute-path contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .io_utils import sha256_file


@dataclass(frozen=True)
class ProjectConfig:
    path: Path
    raw: dict[str, Any]
    sha256: str

    @property
    def dataset_root(self) -> Path:
        return Path(self.raw["paths"]["dataset_root"]).resolve(strict=True)

    @property
    def output_root(self) -> Path:
        return Path(self.raw["paths"]["output_root"]).resolve(strict=False)

    @property
    def split_membership(self) -> dict[str, tuple[str, ...]]:
        section = self.raw["split"]
        return {name: tuple(section[f"{name}_sequences"]) for name in ("train", "val", "test")}


def load_project_config(path: str | Path) -> ProjectConfig:
    target = Path(path).resolve(strict=True)
    value = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("project config must be a schema-v1 mapping")
    if value.get("sensors", {}).get("camera") != "front_l" or value.get("sensors", {}).get("lidar") != "ouster2":
        raise ValueError("only front_l and ouster2 are permitted")
    if "0807_15" not in value.get("split", {}).get("test_sequences", []):
        raise ValueError("0807_15 must remain in the sealed test split")
    return ProjectConfig(path=target, raw=value, sha256=sha256_file(target))

