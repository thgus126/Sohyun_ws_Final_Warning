#!/usr/bin/env python3
"""Evaluate frozen semantic predictions against a bound human validation reference."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import html
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from final_warning.human_gt_semantics import (
    SEMANTIC_CLASSES,
    classification_metrics,
    grouped_classification_metrics,
    join_human_reference_to_predictions,
)
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.rail_object_gt import proposal_recall_metrics


FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _csv_bytes(fieldnames: list[str], rows: list[dict[str, object]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _confusion_png(metrics: dict[str, object]) -> bytes:
    confusion = metrics["confusion_matrix"]
    width, height = 980, 760
    image = Image.new("RGB", (width, height), "#f5f8fc")
    draw = ImageDraw.Draw(image)
    regular = ImageFont.truetype(FONT_REGULAR, 25)
    bold = ImageFont.truetype(FONT_BOLD, 29)
    title = ImageFont.truetype(FONT_BOLD, 34)
    draw.text((45, 28), "Human GT vs frozen semantic prediction", font=title, fill="#12263a")
    left, top, cell_w, cell_h = 295, 150, 205, 145
    draw.text((left + 115, 92), "Prediction", font=bold, fill="#334e68")
    draw.text((35, top + 185), "Human GT", font=bold, fill="#334e68")
    for column, label in enumerate(SEMANTIC_CLASSES):
        draw.multiline_text((left + column * cell_w + 10, top - 68), label.replace("_", "\n"), font=regular, fill="#102a43", align="center")
    maximum = max((value for row in confusion.values() for value in row.values()), default=1)
    for row_index, truth in enumerate(SEMANTIC_CLASSES):
        draw.multiline_text((62, top + row_index * cell_h + 38), truth.replace("_", "\n"), font=regular, fill="#102a43")
        for column, predicted in enumerate(SEMANTIC_CLASSES):
            value = int(confusion[truth][predicted])
            intensity = int(238 - 150 * value / max(1, maximum))
            fill = (intensity, min(245, intensity + 20), 250) if truth == predicted else (255, max(170, 240 - 6 * value), max(170, 240 - 6 * value))
            x0 = left + column * cell_w
            y0 = top + row_index * cell_h
            draw.rounded_rectangle((x0 + 3, y0 + 3, x0 + cell_w - 5, y0 + cell_h - 5), radius=12, fill=fill, outline="#8aa4bd", width=2)
            draw.text((x0 + cell_w / 2 - 10, y0 + cell_h / 2 - 22), str(value), font=bold, fill="#102a43")
    draw.text((45, 700), "Single-reviewer validation pilot; excluded unmatched/uncertain objects are reported separately.", font=regular, fill="#526d82")
    stream = io.BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def _format_metric(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _html(result: dict[str, object]) -> bytes:
    metrics = result["classification_metrics"]
    coverage = result["coverage"]
    per_class = metrics["per_class"]
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(_format_metric(value))}</td>" for value in (
            label,
            per_class[label]["support"],
            per_class[label]["precision"],
            per_class[label]["recall"],
            per_class[label]["f1"],
        )) + "</tr>"
        for label in SEMANTIC_CLASSES
    )
    page = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>Human-GT Semantic Pilot</title>
<style>body{{font:16px sans-serif;max-width:1120px;margin:30px auto;color:#16324f;background:#f6f9fc}}.card{{background:white;padding:20px;margin:16px 0;border-radius:12px;box-shadow:0 2px 12px #d9e2ec}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #bcccdc;padding:10px;text-align:right}}th:first-child,td:first-child{{text-align:left}}.warn{{color:#9c2c2c}}code{{background:#eaf2f8;padding:2px 5px}}</style>
<h1>Human-GT semantic validation pilot</h1>
<div class='card'><h2>핵심 결과</h2><p>분류 가능 표본 <b>{metrics['sample_count']}</b>개 · accuracy <b>{_format_metric(metrics['accuracy'])}</b> · macro F1 <b>{_format_metric(metrics['macro_f1'])}</b> · balanced accuracy <b>{_format_metric(metrics['balanced_accuracy'])}</b></p><p>Accuracy Wilson 95% 구간: <b>{_format_metric(metrics['accuracy_wilson_95_interval'][0])}–{_format_metric(metrics['accuracy_wilson_95_interval'][1])}</b></p></div>
<div class='card'><h2>분류별 지표</h2><table><thead><tr><th>Human GT</th><th>support</th><th>precision</th><th>recall</th><th>F1</th></tr></thead><tbody>{rows}</tbody></table></div>
<div class='card'><h2>혼동행렬</h2><img src='confusion_matrix.png' style='max-width:100%'></div>
<div class='card'><h2>분모와 제외 항목</h2><p>사람이 검토한 객체 {coverage['human_reviewed_objects']}개 중 proposal과 일대일 MATCHED된 {coverage['classification_evaluable_matched_objects']}개만 분류 지표에 포함했습니다. UNCERTAIN {coverage['excluded_from_classification']['UNCERTAIN']}개와 MISSED_NO_PROPOSAL {coverage['excluded_from_classification']['MISSED_NO_PROPOSAL']}개에는 class를 임의로 넣지 않았습니다.</p></div>
<div class='card warn'><h2>해석 제한</h2><p>이 결과는 validation 36프레임, 단일 workspace 검토자의 pilot입니다. UNKNOWN_OBSTACLE support가 매우 작고, test 성능·외부 독립 GT·운영 안전 성능을 뜻하지 않습니다. 예측 score가 frozen inference JSONL에 없어 calibration/AUROC는 계산하지 않았습니다.</p></div>
</html>"""
    return page.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--reference-manifest", required=True)
    parser.add_argument("--inference", required=True)
    parser.add_argument("--inference-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    reference_path = Path(args.reference).resolve(strict=True)
    reference_manifest_path = Path(args.reference_manifest).resolve(strict=True)
    inference_path = Path(args.inference).resolve(strict=True)
    inference_manifest_path = Path(args.inference_manifest).resolve(strict=True)
    reference_manifest = json.loads(reference_manifest_path.read_text(encoding="utf-8"))
    inference_manifest = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    if reference_manifest.get("reference_file_sha256") != sha256_file(reference_path):
        raise ValueError("reference JSONL does not match its manifest")
    if inference_manifest.get("results_sha256") != sha256_file(inference_path):
        raise ValueError("inference JSONL does not match its manifest")
    if reference_manifest.get("split") != "val" or inference_manifest.get("split") != "val":
        raise ValueError("this evaluator is frozen to validation inputs")

    references = _jsonl(reference_path)
    inference_rows = _jsonl(inference_path)
    joined, coverage = join_human_reference_to_predictions(references, inference_rows)
    metrics = classification_metrics(joined)
    result = {
        "schema_version": 1,
        "artifact_type": "single_reviewer_human_gt_semantic_validation_pilot",
        "status": "PASS_VALIDATION_PILOT_WITH_CLAIM_LIMITS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "val",
        "selection": "36 metadata-only uniformly sampled frames; 12 each from 0807_6, 0807_10, 0807_12",
        "ground_truth_source": "Prediction-blind single-workspace-user camera/raw-LiDAR review",
        "coverage": coverage,
        "classification_metrics": metrics,
        "metrics_by_semantic_mode": grouped_classification_metrics(joined, "semantic_mode"),
        "metrics_by_physical_state": grouped_classification_metrics(joined, "physical_state"),
        "metrics_by_rail_relation": grouped_classification_metrics(joined, "rail_relation"),
        "proposal_recall_context": proposal_recall_metrics(references),
        "unavailable_metrics": {
            "confidence_calibration": "NOT_EVALUABLE_SCORE_ABSENT_FROM_FROZEN_INFERENCE",
            "auroc": "NOT_EVALUABLE_SCORE_ABSENT_FROM_FROZEN_INFERENCE",
            "degraded_camera_stratum": "NOT_EVALUATED_CLEAN_VALIDATION_SOURCE_REVIEW_ONLY",
            "formal_test_accuracy": "NOT_RUN_PROTOCOL_MUST_BE_FROZEN_BEFORE_TEST_REVIEW",
        },
        "bindings": {
            "reference_file_sha256": sha256_file(reference_path),
            "reference_manifest_sha256": sha256_file(reference_manifest_path),
            "inference_file_sha256": sha256_file(inference_path),
            "inference_manifest_sha256": sha256_file(inference_manifest_path),
            "checkpoint_sha256": inference_manifest.get("checkpoint_sha256"),
        },
        "claim_boundary": "Validation pilot on human-matched proposals only; not external independent GT, formal test performance, or operational safety performance.",
    }
    result["logical_sha256"] = content_sha256(result)

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    exclusive_write_json(output / "metrics.json", result)
    exclusive_write_bytes(output / "matched_objects.csv", _csv_bytes(list(joined[0].keys()) if joined else [], joined))
    confusion_rows = [
        {"human_gt": truth, **{f"pred_{predicted}": metrics["confusion_matrix"][truth][predicted] for predicted in SEMANTIC_CLASSES}}
        for truth in SEMANTIC_CLASSES
    ]
    exclusive_write_bytes(output / "confusion_matrix.csv", _csv_bytes(["human_gt", *[f"pred_{label}" for label in SEMANTIC_CLASSES]], confusion_rows))
    exclusive_write_bytes(output / "confusion_matrix.png", _confusion_png(metrics))
    exclusive_write_bytes(output / "index.html", _html(result))
    manifest = {
        "schema_version": 1,
        "artifact_type": "human_gt_semantic_validation_pilot_package",
        "status": result["status"],
        "metrics_file_sha256": sha256_file(output / "metrics.json"),
        "matched_objects_file_sha256": sha256_file(output / "matched_objects.csv"),
        "confusion_matrix_csv_sha256": sha256_file(output / "confusion_matrix.csv"),
        "confusion_matrix_png_sha256": sha256_file(output / "confusion_matrix.png"),
        "index_file_sha256": sha256_file(output / "index.html"),
        "test_payload_access_count": 0,
        "model_forward_calls": 0,
        "claim_boundary": result["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
