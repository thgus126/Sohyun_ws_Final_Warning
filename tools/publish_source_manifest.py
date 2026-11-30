#!/usr/bin/env python3
"""Hash the fresh project source/config/document inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    paths: list[Path] = [root / "README.md", root / "pyproject.toml"]
    for directory in ("src", "tools", "tests", "configs", "docs"):
        paths.extend(path for path in (root / directory).rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    inventory = {
        str(path.relative_to(root)): {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        for path in sorted(set(paths))
    }
    report = {
        "schema_version": 1,
        "artifact_type": "fresh_project_source_manifest",
        "root": str(root),
        "file_count": len(inventory),
        "files": inventory,
        "excluded": ["raw dataset", "pretrained weights", "generated outputs", "__pycache__", ".pytest_cache"],
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output, report)
    print(json.dumps({"status": "PASS_SOURCE_MANIFEST", "file_count": len(inventory), "logical_sha256": report["logical_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
