#!/usr/bin/env python3
"""Build a no-clobber local ns-3 bundle for the staged P1 v4 experiments."""

from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path
import csv
import yaml

from final_warning.communication.experiment_v4 import MATRIX_COLUMNS, build_experiment_matrix
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


README_INTRO = """# ns-3.47 P1 experiment suite v4

This successor preserves the v3 payloads and adds controlled RNG runs,
1--5 ms telemetry, offered-load/pacing sweeps, strict CORE priority, and DETAIL
delay. It does not run perception, change geometry, or represent measured LTE-R.

Run from the local bundle directory:
"""


def _render_readme(stages: list[str]) -> str:
    commands = []
    for index, stage in enumerate(stages):
        lifecycle = "--install-sources --build" if index == 0 else "--resume"
        commands.append(
            "python3 run_local_ns3_matrix_v4.py \\\n"
            "  --bundle . \\\n"
            "  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \\\n"
            f"  {lifecycle} --stage {stage}"
        )
    return (
        README_INTRO
        + "\n```bash\n"
        + "\n\n".join(commands)
        + "\n```\n\n"
        + f"Included stages: `{', '.join(stages)}`. Each run is isolated under "
        + "`results/<experiment_id>/`. Copy the complete bundle back to the "
        + "server, then run `tools/analyze_p1_ns3_experiment_v4.py`. Use "
        + "`--max-runs 1` for an initial compile/run smoke test.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport-dir", required=True)
    parser.add_argument("--config", default="configs/communication/p1_ns3_experiment_v4.yaml")
    parser.add_argument("--dataset-label")
    parser.add_argument(
        "--stage",
        action="append",
        default=[],
        help="Include only the named pre-registered stage; repeat to include multiple stages.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    project = Path(__file__).parents[1]
    transport = Path(args.transport_dir).resolve(strict=True)
    config_path = Path(args.config).resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "p1_ns3_experiment.v4":
        raise ValueError("unexpected experiment config schema")
    label = args.dataset_label or str(config["dataset_label"])
    rows = build_experiment_matrix(config, dataset_label=label)
    available_stages = sorted({str(row["stage"]) for row in rows})
    requested_stages = list(dict.fromkeys(args.stage))
    unknown_stages = sorted(set(requested_stages) - set(available_stages))
    if unknown_stages:
        raise ValueError(
            f"unknown --stage values {unknown_stages}; available={available_stages}"
        )
    if requested_stages:
        rows = [row for row in rows if row["stage"] in requested_stages]
    if not rows:
        raise ValueError("experiment matrix is empty after stage filtering")
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    (output / "inputs").mkdir(parents=True)
    (output / "results").mkdir()
    sources = {
        "lte_railway_edge_v4.cc": project / "ns3_integration/lte_railway_edge_v4.cc",
        "edge_trace_replay_v4.h": project / "ns3_integration/edge_trace_replay_v4.h",
        "run_local_ns3_matrix_v4.py": project / "tools/run_local_ns3_matrix_v4.py",
        "experiment_config.yaml": config_path,
        "inputs/p1_raw_schedule_v3.csv": transport / "raw/ns3_tx_schedule_v3.csv",
        "inputs/p1_gzip_full_schedule_v3.csv": transport / "gzip_full/ns3_tx_schedule_v3.csv",
        "inputs/p1_gzip_core_detail_schedule_v3.csv": transport / "gzip_core_detail/ns3_tx_schedule_v3.csv",
    }
    digests = {}
    for relative, source in sources.items():
        target = output / relative
        exclusive_write_bytes(target, source.read_bytes())
        digests[relative] = sha256_file(target)
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=MATRIX_COLUMNS, lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
    exclusive_write_bytes(output / "experiment_matrix.csv", buffer.getvalue().encode("utf-8"))
    stage_counts = {stage: sum(row["stage"] == stage for row in rows) for stage in sorted({row["stage"] for row in rows})}
    exclusive_write_bytes(
        output / "README.md", _render_readme(list(stage_counts)).encode("utf-8")
    )
    exclusive_write_json(output / "bundle_manifest.json", {
        "artifact_type": "p1_ns3_experiment_bundle_v4",
        "status": "READY_FOR_LOCAL_NS3_3_47",
        "dataset_label": label,
        "experiment_count": len(rows),
        "stage_counts": stage_counts,
        "stage_filter": requested_stages,
        "available_stages": available_stages,
        "source_transport_dir": str(transport),
        "source_files": digests,
        "matrix_sha256": sha256_file(output / "experiment_matrix.csv"),
        "ns3_execution_on_server": False,
        "claim_boundary": config["claim_boundary"],
    })
    print({"status": "READY_FOR_LOCAL_NS3_3_47", "experiments": len(rows), "stage_counts": stage_counts})


if __name__ == "__main__":
    main()
