#!/usr/bin/env python3
"""Build a single-file rail-object review UI with embedded image derivatives."""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from build_rail_object_validation_review import _html
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file


def _embedded_jpeg(path: Path, maximum_size: tuple[int, int], quality: int) -> tuple[str, int, tuple[int, int]]:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail(maximum_size, Image.Resampling.LANCZOS)
        stream = BytesIO()
        rgb.save(stream, format="JPEG", quality=quality, subsampling=0, optimize=True)
        payload = stream.getvalue()
        size = rgb.size
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii"), len(payload), size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="outputs/human_review/rail_object_val_uniform_v4")
    parser.add_argument("--output", default="outputs/human_review/rail_object_val_uniform_v5_embedded")
    parser.add_argument("--maximum-width", type=int, default=1400)
    parser.add_argument("--maximum-height", type=int, default=1100)
    parser.add_argument("--jpeg-quality", type=int, default=86)
    args = parser.parse_args()
    source = Path(args.source).resolve(strict=True)
    source_manifest_path = source / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    protocol_path = source / "protocol.json"
    protocol_sha = sha256_file(protocol_path)
    if source_manifest.get("protocol_file_sha256") != protocol_sha:
        raise ValueError("source review protocol does not match its manifest")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    embedded = deepcopy(protocol)
    source_asset_bindings: list[dict[str, object]] = []
    embedded_jpeg_bytes = 0
    rendered_sizes: dict[str, list[int]] = {}
    for row in embedded["rows"]:
        for role, relative in list(row["assets"].items()):
            asset = source / relative
            if not asset.is_file():
                raise FileNotFoundError(asset)
            data_uri, payload_size, rendered_size = _embedded_jpeg(
                asset,
                (args.maximum_width, args.maximum_height),
                args.jpeg_quality,
            )
            source_asset_bindings.append({
                "relative_path": relative,
                "source_sha256": sha256_file(asset),
                "source_size_bytes": asset.stat().st_size,
                "embedded_jpeg_size_bytes": payload_size,
            })
            embedded_jpeg_bytes += payload_size
            rendered_sizes[role] = [int(rendered_size[0]), int(rendered_size[1])]
            row["assets"][role] = data_uri

    page = _html(embedded, protocol_sha)
    page = page.replace(
        "<p class='warn'><b>중요:</b>".encode("utf-8"),
        "<p class='warn'><b>단일파일 embedded successor:</b> 사진은 HTML 내부에 포함되어 있습니다. 원본 검토 asset의 1400×1100 이내 JPEG 파생본입니다.<br><b>중요:</b>".encode("utf-8"),
        1,
    )
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    exclusive_write_bytes(output / "protocol.json", protocol_path.read_bytes())
    exclusive_write_bytes(output / "index.html", page)
    manifest = {
        "schema_version": 1,
        "artifact_type": "single_file_embedded_rail_object_validation_review_package",
        "status": "PENDING_HUMAN_REVIEW",
        "split": protocol["split"],
        "frame_count": len(protocol["rows"]),
        "embedded_asset_count": len(source_asset_bindings),
        "embedded_image_maximum_size_px": [args.maximum_width, args.maximum_height],
        "embedded_jpeg_quality": args.jpeg_quality,
        "representative_rendered_sizes_by_role": rendered_sizes,
        "embedded_jpeg_payload_bytes": embedded_jpeg_bytes,
        "index_file_bytes": len(page),
        "index_file_sha256": sha256_file(output / "index.html"),
        "protocol_file_sha256": protocol_sha,
        "source_review_manifest_sha256": sha256_file(source_manifest_path),
        "source_asset_binding_digest": content_sha256(source_asset_bindings),
        "relative_asset_dependency_count": 0,
        "test_payload_access_count": 0,
        "model_forward_calls": 0,
        "instructions": "Copy or open index.html alone; all review images are embedded data URIs.",
        "claim_boundary": "Portable rendering successor only; review protocol and performance claim boundaries are unchanged.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
