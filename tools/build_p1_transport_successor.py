#!/usr/bin/env python3
"""Build RAW/GZIP_FULL/GZIP_CORE_DETAIL P1 transport inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.p1_transport import build_p1_transport_conditions
from final_warning.io_utils import exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fragment-pacing-ms", type=float, default=1.0)
    parser.add_argument("--gzip-level", type=int, default=9)
    args = parser.parse_args()
    trace_dir = Path(args.trace_dir).resolve(strict=True)
    source = trace_dir / "perception_events.jsonl"
    before = sha256_file(source)
    output = Path(args.output).resolve(strict=False)
    summary = build_p1_transport_conditions(
        events=load_jsonl(source),
        output_dir=output,
        run_id=args.run_id,
        fragment_pacing_ms=args.fragment_pacing_ms,
        compresslevel=args.gzip_level,
    )
    after = sha256_file(source)
    if before != after:
        raise RuntimeError("source trace changed")
    exclusive_write_json(output / "run_manifest.json", {
        "schema_version": 1,
        "artifact_type": "p1_transport_ablation_v3",
        "status": summary["status"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "source_trace": str(source),
        "source_trace_sha256": before,
        "source_trace_unchanged": True,
        "fragment_pacing_ms": args.fragment_pacing_ms,
        "gzip_level": args.gzip_level,
        "summary": summary,
    })
    print(summary)


if __name__ == "__main__":
    main()

