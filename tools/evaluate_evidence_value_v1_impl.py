#!/usr/bin/env python3
"""Compile evidence_value.v1 reader submissions and optional matched ns-3 results."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np

from final_warning.evidence_value import REPRESENTATIONS, metrics_by_representation, validate_responses
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, exclusive_write_jsonl, sha256_file


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[Mapping[str, Any]], fields: list[str] | None = None) -> None:
    columns = fields or sorted({key for row in rows for key in row})
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    exclusive_write_bytes(path, stream.getvalue().encode("utf-8"))


def _read_submissions(paths: list[Path], protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    forms: set[str] = set()
    reviewers: set[str] = set()
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("schema") != protocol.get("schema") or value.get("protocol_id") != protocol.get("protocol_id"):
            raise ValueError(f"submission protocol mismatch: {path}")
        if value.get("protocol_sha256") != protocol.get("logical_sha256"):
            raise ValueError(f"submission logical protocol hash mismatch: {path}")
        form, reviewer = str(value.get("form_id")), str(value.get("reviewer_id"))
        if form in forms:
            raise ValueError(f"duplicate submitted form: {form}")
        if reviewer in reviewers:
            raise ValueError(f"one reviewer must not submit multiple forms: {reviewer}")
        forms.add(form); reviewers.add(reviewer)
        rows.extend(value.get("responses", []))
    return validate_responses(protocol, rows)


def _deadline_rows(
    metric_rows: list[Mapping[str, Any]], responses: list[Mapping[str, Any]], network_path: Path | None,
) -> list[dict[str, Any]]:
    if network_path is None:
        return [{
            "representation": rep,
            "status": "NOT_EVALUABLE_PENDING_MATCHED_NS3_REPLAY",
            "reader_metric": next((m.get("occupancy_macro_f1") for m in metric_rows if m["representation"] == rep), None),
            "deadline_delivery_rate": None,
            "deadline_adjusted_occupancy_macro_f1": None,
        } for rep in REPRESENTATIONS]
    network = _csv(network_path)
    by_trial = {str(row.get("trial_id")): row for row in network}
    if len(by_trial) != len(network):
        raise ValueError("duplicate trial_id in network results")
    response_by_id = {str(row["trial_id"]): row for row in responses}
    if not set(response_by_id).issubset(by_trial):
        raise ValueError("network results do not cover every completed reader trial")
    result = []
    for rep in REPRESENTATIONS:
        trials = [row for row in responses if row["representation"] == rep]
        on_time = []
        for row in trials:
            value = str(by_trial[row["trial_id"]].get("deadline_met", "")).strip().lower()
            if value not in {"0", "1", "true", "false"}:
                raise ValueError("deadline_met must be 0/1/true/false")
            on_time.append(value in {"1", "true"})
        reader_metric = next((m.get("occupancy_macro_f1") for m in metric_rows if m["representation"] == rep), None)
        delivery = float(np.mean(on_time)) if on_time else None
        result.append({
            "representation": rep,
            "status": "EVALUATED_MATCHED_NS3_AND_READER_RESULTS",
            "reader_metric": reader_metric,
            "deadline_delivery_rate": delivery,
            # A missed deadline counts as unavailable evidence, not as an invented reader decision.
            "deadline_adjusted_occupancy_macro_f1": None if reader_metric is None or delivery is None else float(reader_metric) * delivery,
        })
    return result


def _plot(size_rows: list[Mapping[str, str]], metric_rows: list[Mapping[str, Any]], deadline_rows: list[Mapping[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for rep in REPRESENTATIONS:
        sizes = [int(row["total_transmitted_bytes"]) for row in size_rows if row["representation"] == rep]
        metric = next(row for row in metric_rows if row["representation"] == rep)
        y = metric.get("occupancy_macro_f1")
        if y is None:
            continue
        x = float(np.median(sizes))
        deadline = next(row for row in deadline_rows if row["representation"] == rep).get("deadline_adjusted_occupancy_macro_f1")
        ax.scatter([x], [float(y)], s=100, label=rep)
        ax.annotate(rep.replace("P1_CORE_", "+"), (x, float(y)), xytext=(5, 7), textcoords="offset points")
        if deadline is not None:
            ax.plot([x, x], [float(deadline), float(y)], linestyle="--", alpha=.5)
            ax.scatter([x], [float(deadline)], marker="x", s=70)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Median transmitted bytes per frame (log scale)")
    ax.set_ylabel("Occupancy Macro-F1")
    ax.set_title("evidence_value.v1 pilot Pareto (x = deadline-adjusted when available)")
    ax.grid(True, alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", default="outputs/evidence_value/evidence_value_v1_pilot36_v1")
    parser.add_argument("--reference", default="outputs/gt/rail_object_val_uniform_v1/reference.jsonl")
    parser.add_argument("--submission", action="append", required=True)
    parser.add_argument("--network-results", default=None, help="Optional CSV: trial_id,deadline_met (plus arbitrary telemetry columns)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    pilot = Path(args.pilot).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    protocol = json.loads((pilot / "reader_protocol.json").read_text(encoding="utf-8"))
    responses = _read_submissions([Path(p).resolve(strict=True) for p in args.submission], protocol)
    references = _jsonl(Path(args.reference).resolve(strict=True))
    metrics = metrics_by_representation(references, responses)
    deadlines = _deadline_rows(metrics, responses, Path(args.network_results).resolve(strict=True) if args.network_results else None)
    size_rows = _csv(pilot / "size_by_representation.csv")
    exclusive_write_jsonl(output / "reader_responses.jsonl", responses)
    _write_csv(output / "metrics_by_representation.csv", metrics)
    _write_csv(output / "deadline_adjusted_metrics.csv", deadlines)
    _plot(size_rows, metrics, deadlines, output / "evidence_value_pareto.png")
    forms = sorted({str(row["form_id"]) for row in responses})
    status = "PASS_COMPLETE_COUNTERBALANCED_PILOT" if forms == ["A", "B", "C", "D"] and len(responses) == 144 else "PARTIAL_PILOT_FORMS"
    manifest = {
        "schema": "evidence_value.v1",
        "artifact_type": "evidence_value_reader_evaluation",
        "status": status,
        "forms": forms,
        "completed_response_count": len(responses),
        "protocol_sha256": sha256_file(pilot / "reader_protocol.json"),
        "reference_sha256": sha256_file(args.reference),
        "network_results_sha256": sha256_file(args.network_results) if args.network_results else None,
        "claim_boundary": "Pilot performance against a single-reviewer reference; not independent final or railway safety performance.",
    }
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
