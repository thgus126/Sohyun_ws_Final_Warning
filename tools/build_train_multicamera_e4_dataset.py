#!/usr/bin/env python3
"""Train-only, versioned E4 camera evidence extension; does not change policy/runtime."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import csv
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, exclusive_write_jsonl, content_sha256
from final_warning.camera_occlusion import (ProtectionWindowOcclusionConfig,
    build_protection_window_contamination, apply_protection_window_contamination)
from build_multicamera_e4_pilot import (CAMERAS, EVENTS, read_json, fingerprint, image_index, encode_jpeg, stats)

VARIANTS = {"ORIGINAL": (), "PRIMARY_FROST": ("front_l",),
            "PRIMARY_LEFT_FROST": ("front_l", "front_left"), "ALL_FROST": CAMERAS}
CONDITIONS = ("CLEAR", "PARTIAL", "DEGRADED", "UNCERTAIN")
VISIBILITY = ("READABLE", "PARTLY_READABLE", "NOT_VISIBLE", "UNCERTAIN")
INFORMATION = ("NONE", "CONTEXT", "OBJECT_DETAIL", "UNCERTAIN")
BASE_SEED = 20261216
RECIPE = ProtectionWindowOcclusionConfig(major_blob_count=16, speck_count=96,
    alpha_max=0.98, edge_blur_sigma_px=24.0, content_blur_sigma_px=26.0,
    tint_rgb=(214, 225, 235))


def seed_for(sequence, camera):
    return int.from_bytes(hashlib.sha256(f"{BASE_SEED}/{sequence}/{camera}".encode()).digest()[:4], "big")


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def png_bytes(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def csv_bytes(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def remember(before, path):
    path = Path(path).resolve(strict=True)
    if str(path) not in before:
        before[str(path)] = fingerprint(path)
    return path


def bind_views(sequence, anchor, multi, by_pair, indexes):
    pair = (anchor["frames"]["front_l"], anchor["frames"]["ouster2"])
    match = by_pair.get(pair)
    method = "EXACT_SHARED_FRONT_L_AND_OS2_METADATA_ROW"
    missing = {}
    if match is None:
        method = "CAMERA_ONLY_NEAREST_WITH_EXISTING_OFFSETS_FULL_SENSOR_ROW_MISSING"
        reference = anchor["raw_timestamps_ns"]["ouster2"]
        match = {"sync_frame": None, "frames": {}, "raw_timestamps_ns": {}, "adjusted_timestamps_ns": {}}
        for camera in CAMERAS:
            offset = multi["applied_offsets_ns"][camera]
            if camera == "front_l":
                fid = anchor["frames"][camera]
                stamp = indexes[camera][fid][1]
                delta = abs(stamp + offset - reference)
            else:
                ranked = sorted((abs(ts + offset - reference), fid, ts)
                                for fid, (_, ts) in indexes[camera].items())
                delta, fid, stamp = ranked[0]
                if len(ranked) > 1 and ranked[1][0] == delta:
                    raise ValueError("Ambiguous camera match")
            if delta > multi["slop_ns"]:
                if camera == "front_l":
                    raise ValueError(f"Canonical primary anchor exceeds tolerance: {sequence}")
                missing[camera] = {"camera_id": camera, "source_status": "MISSING_SYNC", "source_path": None,
                    "source_frame": None, "observation_timestamp_ns": None, "adjusted_timestamp_ns": None,
                    "nearest_candidate_adjusted_delta_ms": delta / 1e6,
                    "existing_slop_ms": multi["slop_ns"] / 1e6,
                    "reason": "NEAREST_CAMERA_EXCEEDS_ORIGINAL_SYNC_TOLERANCE"}
                continue
            match["frames"][camera] = fid
            match["raw_timestamps_ns"][camera] = stamp
            match["adjusted_timestamps_ns"][camera] = stamp + offset
    views = []
    for camera in CAMERAS:
        if camera in missing:
            views.append(missing[camera])
            continue
        fid = match["frames"][camera]
        path, stamp = indexes[camera][fid]
        offset = multi["applied_offsets_ns"][camera]
        if stamp != match["raw_timestamps_ns"][camera] or stamp + offset != match["adjusted_timestamps_ns"][camera]:
            raise ValueError("Filename/metadata timestamp mismatch")
        views.append({"camera_id": camera, "source_status": "AVAILABLE", "source_path": str(path), "source_frame": fid,
                      "observation_timestamp_ns": stamp, "adjusted_timestamp_ns": stamp + offset,
                      "offset_method": multi["offset_estimates"][camera]["method"], "applied_offset_ns": offset})
    if views[0]["source_frame"] != pair[0] or views[0]["observation_timestamp_ns"] != anchor["raw_timestamps_ns"]["front_l"]:
        raise ValueError("Canonical anchor changed")
    raw = [v["observation_timestamp_ns"] for v in views if v["source_status"] == "AVAILABLE"]
    adjusted = [v["adjusted_timestamp_ns"] for v in views if v["source_status"] == "AVAILABLE"]
    if max(adjusted) - min(adjusted) > multi["slop_ns"]:
        raise ValueError("Camera group exceeds original sync tolerance")
    return {"views": views, "mapping_source": method, "multi_sync_frame": match["sync_frame"],
            "raw_camera_span_ms": (max(raw) - min(raw)) / 1e6,
            "adjusted_camera_span_ms": (max(adjusted) - min(adjusted)) / 1e6,
            "camera_span_available_count": len(raw)}


def plan(output):
    config_path = ROOT / "configs/project_t7_successor.yaml"
    config = yaml.safe_load(config_path.read_text())
    dataset = Path(config["paths"]["dataset_root"]).resolve(strict=True)
    if output == dataset or dataset in output.parents or output in dataset.parents:
        raise ValueError("Output and raw dataset must be disjoint")
    source_bundle = ROOT / "outputs/communication/train_multi_event_communication_dataset_v2"
    events = jsonl(source_bundle / "events.jsonl")
    if len(events) != 30 or len({e["event_id"] for e in events}) != len(events):
        raise ValueError("Expected 30 unique frozen train events")
    before = {}
    protected = [config_path, source_bundle / "events.jsonl", source_bundle / "evidence_catalog.jsonl",
                 source_bundle / "dataset_manifest.json", Path(__file__),
                 ROOT / "tools/build_multicamera_e4_pilot.py", ROOT / "src/final_warning/camera_occlusion.py",
                 ROOT / "outputs/evidence_value/e4_multicamera_train_pilot_v1/visual_review.json"]
    for path in protected:
        remember(before, path)
    planned, sequence_audit = [], []
    for sequence in sorted({e["sequence"] for e in events}):
        if sequence not in config["split"]["train_sequences"]:
            raise PermissionError(f"Non-train sequence forbidden: {sequence}")
        base_path = remember(before, dataset / sequence / "_time_sync_front_l_v1/sync_metadata.json")
        multi_path = remember(before, dataset / sequence / "_time_sync_v2/sync_metadata.json")
        base, multi = read_json(base_path), read_json(multi_path)
        if base["status"] != "success" or multi["status"] != "success" or base["sequence"] != sequence or multi["bag_name"] != sequence:
            raise ValueError("Invalid source sync metadata")
        indexes = {c: image_index(dataset / sequence / c) for c in CAMERAS}
        by_pair = {}
        for match in multi["matches"]:
            key = (match["frames"]["front_l"], match["frames"]["ouster2"])
            if key in by_pair:
                raise ValueError("Duplicate sync pair")
            by_pair[key] = match
        sequence_audit.append({"sequence": sequence, "camera_file_counts": {c: len(indexes[c]) for c in CAMERAS},
                               "metadata_paths": [str(base_path), str(multi_path)], "slop_ns": multi["slop_ns"],
                               "applied_offsets_ns": {c: multi["applied_offsets_ns"][c] for c in CAMERAS}})
        for event in (e for e in events if e["sequence"] == sequence):
            if event["split"] != "train":
                raise ValueError("Source event split mismatch")
            window = [r for r in base["matches"] if int(event["trigger_sync_frame"]) <= int(r["sync_frame"]) <= int(event["end_sync_frame"])]
            if not window or window[0]["sync_frame"] != event["trigger_sync_frame"] or window[-1]["sync_frame"] != event["end_sync_frame"]:
                raise ValueError("Event endpoints absent from canonical roster")
            selected = sorted({round((len(window) - 1) * f) for f in (0.0, 0.2, 0.5, 0.8)})
            for version, index in enumerate(selected, 1):
                anchor = window[index]
                row = {"sample_id": f"{sequence}_{anchor['sync_frame']}", "event_id": event["event_id"],
                       "sequence": sequence, "split": "train", "group_id": sequence,
                       "base_sync_frame": anchor["sync_frame"], "os2_source_frame_ref": anchor["frames"]["ouster2"],
                       "event_trigger_timestamp_ns": event["observation_trigger_timestamp_ns"],
                       "refresh_version": version, "is_trigger_anchor": index == 0,
                       "anchor_pseudo_classes_not_gt": event["anchor_class_counts"],
                       "stress_eligible": (sequence, event["trigger_sync_frame"]) in EVENTS,
                       **bind_views(sequence, anchor, multi, by_pair, indexes)}
                for view in row["views"]:
                    if view["source_status"] != "AVAILABLE":
                        continue
                    remember(before, view["source_path"])
                    view["source_sha256"] = before[view["source_path"]]["sha256"]
                planned.append(row)
    if len({r["sample_id"] for r in planned}) != len(planned):
        raise ValueError("Duplicate selected sample")
    return events, planned, before, sequence_audit, config


def materialize(output, relative, image, metadata):
    start = time.perf_counter_ns()
    payload, size = encode_jpeg(image, metadata["width"], metadata["quality"])
    elapsed = (time.perf_counter_ns() - start) / 1e6
    exclusive_write_bytes(output / relative, payload)
    return {"path": relative, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
            "size_px": size, "resize_encode_ms": elapsed, "generation_status": "MATERIALIZED", **metadata}


def protocol_for(samples, variants):
    row_ids = [f"{s['sample_id']}/{v}" for s in samples for v in variants if v == "ORIGINAL" or s["stress_eligible"]]
    protocol = {"schema": "e4_multicamera_reader_protocol.v1", "row_ids": row_ids,
        "source_binding_sha256": content_sha256(samples),
        "purpose": "Side-by-side descriptive visibility audit; NOT blinded accuracy/utility measurement",
        "condition_options": CONDITIONS, "visibility_options": VISIBILITY,
        "additional_information_options": INFORMATION, "camera_ids": CAMERAS,
        "review_profile": "wire_640_q60", "higher_resolution_is_reference_only": True,
        "instructions_ko": ["동일 사건·시점의 3개 카메라를 비교합니다. 관심 객체는 사건의 초안 종류를 참고하되, 교차 카메라 ID는 확인되지 않았습니다.",
            "각 카메라의 가림 상태와 관심 객체를 판독할 수 있는지 선택합니다. 화면 밖/가림/불분명은 구분 가능한 경우 메모하세요.",
            "1280px는 원인 확인용입니다. 판독 평가는 실제 전송용 640px로 돌아와서 입력하세요.",
            "정답 확신이 없으면 UNCERTAIN을 선택합니다. 원본도 가릴 수 있고 합성본도 읽힐 수 있습니다.",
            "추가 카메라가 주는 정보는 주관적 검토 기록이며 정확도나 PPO 보상값으로 바로 쓰지 않습니다."],
        "no_human_gt_or_object_identity_binding": True, "formal_utility_status": "NOT_MEASURED"}
    protocol["protocol_sha256"] = content_sha256(protocol)
    return protocol


def render_ui(output, rows, assets, protocol):
    # Embed wire and reference images: no local file fetch/CORS dependency.
    media = {a["asset_id"]: {p: "data:image/jpeg;base64," + base64.b64encode((output / a[p]["path"]).read_bytes()).decode()
                            for p in ("wire", "review")} for a in assets if a["source"]["source_status"] == "AVAILABLE"}
    display = []
    by_id = {a["asset_id"]: a for a in assets}
    for row in rows:
        display.append({"row_id": row["row_id"], "sample_id": row["sample_id"], "variant": row["variant"],
                        "event_id": row["event_id"], "pseudo_classes": row["anchor_pseudo_classes_not_gt"],
                        "views": [{"camera": c, "asset_id": aid, "bytes": by_id[aid]["wire"]["bytes"] if by_id[aid]["wire"] else None,
                                   "source_status": by_id[aid]["source"]["source_status"]}
                                  for c, aid in row["view_asset_ids"].items()]})
    template = ROOT / "tools/templates/train_multicamera_e4_review.html"
    text = template.read_text()
    data = {"rows": display, "media": media, "protocol": protocol}
    text = text.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    exclusive_write_bytes(output / "index.html", text.encode())


def build(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    events, planned, before, sequence_audit, config = plan(output)
    remember(before, ROOT / "tools/templates/train_multicamera_e4_review.html")
    output.mkdir(parents=True, exist_ok=False)
    exclusive_write_json(output / ".incomplete", {"status": "BUILDING"})
    exclusive_write_json(output / "source_audit_before.json", before)
    exclusive_write_json(output / "selection_plan.json", {"samples": planned, "sequences": sequence_audit,
        "sampling": "Trigger plus 20%, 50%, 80% of existing event roster; deduplicated for short events",
        "stress_events": [list(x) for x in EVENTS], "synthetic_variants": VARIANTS,
        "selection_not_causal_event_detection": True, "master_seed": BASE_SEED,
        "recipe": RECIPE.to_dict(), "split_policy": "All are train DEVELOPMENT_ONLY; sequence group preserved; no final test created"})
    exclusive_write_jsonl(output / "events.jsonl", events)
    for path in (Path(__file__), ROOT / "tools/build_multicamera_e4_pilot.py", ROOT / "src/final_warning/camera_occlusion.py",
                 ROOT / "tools/templates/train_multicamera_e4_review.html"):
        exclusive_write_bytes(output / "code_snapshot" / path.name, path.read_bytes())
    exclusive_write_bytes(output / "pilot_ai_observations_not_gt.json", (ROOT / "outputs/evidence_value/e4_multicamera_train_pilot_v1/visual_review.json").read_bytes())
    protocol = protocol_for(planned, VARIANTS)
    exclusive_write_json(output / "reader_protocol.json", protocol)
    fields, assets, masks, rows, catalog = {}, [], [], [], []
    key_to_id = {}
    start_all = time.perf_counter()
    cv2.setNumThreads(1)
    for sample in planned:
        for view in sample["views"]:
            if view["source_status"] != "AVAILABLE":
                camera = view["camera_id"]
                aid = f"{sample['sample_id']}/{camera}/ORIGINAL"
                assets.append({"asset_id": aid, "sample_id": sample["sample_id"], "sequence": sample["sequence"],
                    "split": "train", "camera_id": camera, "kind": "ORIGINAL", "source": view,
                    "decode_ms": None, "transform_ms": None, "mask_id": None, "wire": None, "review": None,
                    "camera_condition_gt": None, "target_visibility_gt": None})
                key_to_id[(sample["sample_id"], camera, "ORIGINAL")] = aid
                if sample["stress_eligible"]:
                    raise ValueError("Synthetic stress must not fabricate a missing camera")
                continue
            start = time.perf_counter_ns()
            with Image.open(view["source_path"]) as source:
                if source.format != "PNG" or source.mode != "RGB" or source.size != (1920, 1536):
                    raise ValueError(f"Unexpected audited source format: {view['source_path']}")
                rgb = source.copy()
            decode_ms = (time.perf_counter_ns() - start) / 1e6
            originals = np.asarray(rgb)
            transforms = [("ORIGINAL", rgb, 0.0, None)]
            camera = view["camera_id"]
            if sample["stress_eligible"]:
                field_key = (sample["sequence"], camera)
                if field_key not in fields:
                    seed = seed_for(*field_key)
                    field = build_protection_window_contamination(rgb.size, seed=seed, config=RECIPE)
                    fields[field_key] = field
                    mask_id = "/".join(field_key)
                    relative = f"masks/{mask_id}.png"
                    exclusive_write_bytes(output / relative, png_bytes(Image.fromarray(field.binary_mask * 255)))
                    buf = BytesIO()
                    np.save(buf, field.alpha, allow_pickle=False)
                    exclusive_write_bytes(output / f"masks/{mask_id}_alpha.npy", buf.getvalue())
                    masks.append({"mask_id": mask_id, "seed": seed, "recipe": RECIPE.to_dict(),
                                  "binary_path": relative, "alpha_path": f"masks/{mask_id}_alpha.npy",
                                  "binary_coverage": float(field.binary_mask.mean()), "alpha_mean": float(field.alpha.mean()),
                                  "alpha_max": float(field.alpha.max()), "object_mask_coverage": None,
                                  "placement": "FIXED_IMAGE_COORDINATES_NOT_OBJECT_TARGETED"})
                start = time.perf_counter_ns()
                altered = apply_protection_window_contamination(originals, fields[field_key])
                transform_ms = (time.perf_counter_ns() - start) / 1e6
                if not np.array_equal(originals, np.asarray(rgb)):
                    raise RuntimeError("Source in-memory pixels modified")
                transforms.append(("SYNTHETIC_FROST", Image.fromarray(altered), transform_ms, "/".join(field_key)))
            for kind, image, transform_ms, mask_id in transforms:
                aid = f"{sample['sample_id']}/{camera}/{kind}"
                prefix = f"payloads/{sample['sample_id']}/{camera}/{kind.lower()}"
                asset = {"asset_id": aid, "sample_id": sample["sample_id"], "sequence": sample["sequence"],
                         "split": "train", "camera_id": camera, "kind": kind, "source": view,
                         "decode_ms": decode_ms, "transform_ms": transform_ms, "mask_id": mask_id,
                         "camera_condition_gt": None, "target_visibility_gt": None}
                if kind != "ORIGINAL":
                    master = f"{prefix}.png"
                    exclusive_write_bytes(output / master, png_bytes(image))
                    asset["synthetic_master"] = {"path": master, **fingerprint(output / master)}
                for profile, width, quality in (("wire", 640, 60), ("review", 1280, 90)):
                    asset[profile] = materialize(output, f"{prefix}_{profile}.jpg", image, {"width": width, "quality": quality})
                assets.append(asset)
                key_to_id[(sample["sample_id"], camera, kind)] = aid
        for variant, altered_cameras in VARIANTS.items():
            if variant != "ORIGINAL" and not sample["stress_eligible"]:
                continue
            view_ids = {c: key_to_id[(sample["sample_id"], c, "SYNTHETIC_FROST" if c in altered_cameras else "ORIGINAL")] for c in CAMERAS}
            rows.append({**{k: v for k, v in sample.items() if k != "views"},
                         "row_id": f"{sample['sample_id']}/{variant}", "variant": variant,
                         "source_kind": "REAL_ORIGINAL" if variant == "ORIGINAL" else "SYNTHETIC_STRESS",
                         "view_asset_ids": view_ids, "synthetic_cameras": list(altered_cameras)})
        print(json.dumps({"sample": sample["sample_id"], "assets": len(assets)}), flush=True)
    by_id = {a["asset_id"]: a for a in assets}
    for row in rows:
        for camera in CAMERAS:
            a = by_id[row["view_asset_ids"][camera]]
            # E2 context/refresh is not a replacement of the existing frozen E2.
            catalog.append({"schema": "e4_multicamera_candidate.v1", "evidence_id": f"{row['event_id']}/{row['variant']}/{camera}/v{row['refresh_version']:03d}",
                "event_id": row["event_id"], "variant": row["variant"], "split": "train", "group_id": row["sequence"],
                "sample_id": row["sample_id"], "evidence_version": row["refresh_version"],
                "representation": "PRIMARY_RGB_CONTEXT" if camera == "front_l" else "E4_ADDITIONAL_CAMERA_STILL",
                "camera_id": camera, "asset_id": a["asset_id"], "payload": a["wire"],
                "observation_timestamp_ns": a["source"]["observation_timestamp_ns"],
                "adjusted_timestamp_ns": a["source"]["adjusted_timestamp_ns"],
                "observation_time_basis": "RECORDED_SENSOR_TIMESTAMP_NOT_NS3_TIME",
                "source_status": a["source"]["source_status"],
                "generation_status": "MATERIALIZED" if a["wire"] else "NOT_AVAILABLE_MISSING_SYNC",
                "generation_ms": {"decode": a["decode_ms"], "transform": a["transform_ms"], "resize_encode": a["wire"]["resize_encode_ms"] if a["wire"] else None},
                "timing_status": "SINGLE_PASS_CPU_MEASUREMENT_NOT_RUNTIME_BENCHMARK",
                "trigger_sim_time_ms": None, "ready_sim_time_ms": None, "deadline_sim_time_ms": None,
                "requires_ns3_scenario_mapping": True, "dependencies": [], "policy_integrated": False,
                "synthetic_metadata_for_offline_audit_only": row["variant"] != "ORIGINAL"})
    size_rows = []
    for row in rows:
        values = {c: by_id[aid]["wire"]["bytes"] if by_id[aid]["wire"] else None for c, aid in row["view_asset_ids"].items()}
        size_rows.append({"row_id": row["row_id"], "event_id": row["event_id"], "split": row["split"],
                          "source_kind": row["source_kind"], "variant": row["variant"], **values,
                          "E4_left_plus_right_bytes": values["front_left"] + values["front_right"] if values["front_left"] is not None and values["front_right"] is not None else None,
                          "all_three_bytes": sum(values.values()) if all(v is not None for v in values.values()) else None})
    exclusive_write_jsonl(output / "samples.jsonl", rows)
    exclusive_write_jsonl(output / "assets.jsonl", assets)
    exclusive_write_jsonl(output / "evidence_catalog.jsonl", catalog)
    exclusive_write_json(output / "masks.json", masks)
    exclusive_write_bytes(output / "size_by_camera_and_condition.csv", csv_bytes(size_rows))
    summary = []
    for variant in VARIANTS:
        for camera in (*CAMERAS, "E4_left_plus_right_bytes"):
            selected = [r[camera] for r in size_rows if r["variant"] == variant]
            values = [v for v in selected if v is not None]
            summary.append({"variant": variant, "representation": camera, "sample_count": len(values),
                            "missing_count": len(selected) - len(values),
                            **{f"bytes_{k}": v for k, v in stats(values).items()},
                            "readability_accuracy": None, "utility_gain": None,
                            "evaluation_status": "PENDING_INDEPENDENT_REFERENCE_AND_READER_TEST"})
    exclusive_write_bytes(output / "metrics_by_condition.csv", csv_bytes(summary))
    render_ui(output, rows, assets, protocol)
    after = {path: fingerprint(path) for path in before}
    exclusive_write_json(output / "source_audit_after.json", after)
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        raise RuntimeError(f"Source integrity changed: {changed}")
    manifest = {"schema": "train_multicamera_e4_dataset.v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "event_count": len(events), "sequence_count": len(sequence_audit), "original_samples": len(planned),
        "review_rows": len(rows), "unique_assets": len(assets), "catalog_rows": len(catalog),
        "rows_by_variant": dict(Counter(r["variant"] for r in rows)), "master_seed": BASE_SEED,
        "all_source_files_unchanged": True, "audited_source_files": len(before),
        "raw_camera_files": len({v["source_path"] for s in planned for v in s["views"] if v["source_path"] is not None}),
        "missing_sync_views": [{"sample_id": s["sample_id"], **v} for s in planned for v in s["views"] if v["source_status"] != "AVAILABLE"],
        "materialized_asset_count": sum(a["wire"] is not None for a in assets),
        "validation_test_payload_access": 0, "lidar_radar_payload_access": 0,
        "original_source_bundle": "outputs/communication/train_multi_event_communication_dataset_v2",
        "existing_perception_geometry_policy_modified": False, "split": "train", "role": "DEVELOPMENT_ONLY",
        "future_split_group": "sequence; all events/refreshes/cameras/synthetic children inherit group",
        "formal_accuracy_utility_status": "NOT_MEASURED", "human_review_status": "PENDING",
        "prior_ai_review_scope": "4 prior events / 12 prior timestamps only; see pilot_ai_observations_not_gt.json",
        "timestamp_caveat": "auto_nearest_phase_median offsets do not establish exposure synchronization",
        "camera_caveat": "Additional views overlap substantially; not opposite sides of crossing",
        "synthetic_caveat": "Controlled frosting over existing real conditions; no claimed object-specific coverage or real-weather accuracy",
        "policy_contract": "EXTENSION_ONLY; existing E0 mandatory/E1 fallback/E2-E3 PPO/E4 stream remains unchanged",
        "next_policy_contract": "E4 left/right still candidates require explicit schema/action/version update before use",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version,
                    "opencv": cv2.__version__, "cpu_threads_opencv": 1, "elapsed_s": time.perf_counter() - start_all},
        "code_snapshot_hashes": {p.name: fingerprint(p)["sha256"] for p in sorted((output / "code_snapshot").iterdir())}}
    exclusive_write_json(output / "dataset_manifest.json", manifest)
    exclusive_write_bytes(output / "README.md", ("# E4 추가 카메라 데이터 — 개발용\n\n"
        "index.html 하나를 브라우저에서 열면 모든 사진과 검토 입력을 볼 수 있습니다.\n"
        "원본 30개 train 사건을 연결했으며, 이전 pilot 4개 사건에만 통제된 합성 frost를 추가했습니다.\n"
        "새로운 E4 후보는 front_left/front_right의 독립 사진입니다. 기존 통신 action이나 E0–E3는 변경하지 않았습니다.\n\n"
        "reader_protocol.json을 읽고 640px 모드에서 검토한 뒤 JSON을 내보내세요. 1280px는 참고용입니다.\n"
        "가림/판독성 검토는 정답과 교차 시점 객체 ID가 없는 주관적 기록이며, 분류 정확도나 PPO 효용값이 아닙니다.\n"
        "모든 파생본은 원본과 같은 train/sequence 그룹입니다. 최종 독립 평가 세트는 만들거나 접근하지 않았습니다.\n"
        "원시 관측시각을 ns-3 시각으로 해석하지 마세요. trigger/ready/deadline 시뮬레이션 시각은 아직 null입니다.\n"
        "원본 natural occlusion과 합성 stress를 섞어 정확도를 주장하지 마세요.\n").encode())
    result = validate(output)
    exclusive_write_json(output / "validation_report.json", result)
    (output / ".incomplete").unlink()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def validate(output):
    manifest = read_json(output / "dataset_manifest.json")
    rows, assets, catalog = (jsonl(output / n) for n in ("samples.jsonl", "assets.jsonl", "evidence_catalog.jsonl"))
    before, after = (read_json(output / n) for n in ("source_audit_before.json", "source_audit_after.json"))
    if before != after:
        raise ValueError("Source before/after audit mismatch")
    for path, expected in before.items():
        if fingerprint(path) != expected:
            raise ValueError(f"Source changed: {path}")
    if len(rows) != manifest["review_rows"] or len(assets) != manifest["unique_assets"] or len(catalog) != manifest["catalog_rows"]:
        raise ValueError("Count mismatch")
    if len({r["row_id"] for r in rows}) != len(rows) or len({c["evidence_id"] for c in catalog}) != len(catalog):
        raise ValueError("Duplicate IDs")
    by_id = {a["asset_id"]: a for a in assets}
    if len(by_id) != len(assets):
        raise ValueError("Duplicate assets")
    for asset in assets:
        if asset["source"]["source_status"] == "MISSING_SYNC":
            if asset["wire"] is not None or asset["review"] is not None or asset["source"]["source_path"] is not None:
                raise ValueError("Missing sensor must not have fabricated payload")
            continue
        for profile in ("wire", "review"):
            item = asset[profile]
            path = (output / item["path"]).resolve(strict=True)
            if output.resolve() not in path.parents:
                raise ValueError("Escaping payload path")
            actual = fingerprint(path)
            if actual["size"] != item["bytes"] or actual["sha256"] != item["sha256"]:
                raise ValueError("Corrupt payload")
            with Image.open(path) as image:
                image.load()
                if list(image.size) != item["size_px"]:
                    raise ValueError("Image dimensions changed")
        if asset.get("synthetic_master"):
            item = asset["synthetic_master"]
            actual = fingerprint(output / item["path"])
            if actual["sha256"] != item["sha256"] or actual["size"] != item["size"]:
                raise ValueError("Corrupt synthetic master")
    originals = {r["sample_id"]: r for r in rows if r["variant"] == "ORIGINAL"}
    for row in rows:
        parent = originals[row["sample_id"]]
        if row["split"] != "train" or (row["event_id"], row["group_id"]) != (parent["event_id"], parent["group_id"]):
            raise ValueError("Variant/event split leakage")
        for camera, aid in row["view_asset_ids"].items():
            a = by_id[aid]
            expected_kind = "SYNTHETIC_FROST" if camera in VARIANTS[row["variant"]] else "ORIGINAL"
            if a["sample_id"] != row["sample_id"] or a["camera_id"] != camera or a["kind"] != expected_kind:
                raise ValueError("Variant/camera binding mismatch")
    for item in catalog:
        a = by_id[item["asset_id"]]
        if item["payload"] != a["wire"] or item["observation_timestamp_ns"] != a["source"]["observation_timestamp_ns"]:
            raise ValueError("Catalog binding mismatch")
        if any(item[k] is not None for k in ("trigger_sim_time_ms", "ready_sim_time_ms", "deadline_sim_time_ms")):
            raise ValueError("Fabricated simulation timestamp")
    protocol = read_json(output / "reader_protocol.json")
    digest = protocol.pop("protocol_sha256")
    if content_sha256(protocol) != digest or set(protocol["row_ids"]) != {r["row_id"] for r in rows}:
        raise ValueError("Reader protocol binding mismatch")
    # Reconstruct one fixed field/master per camera/sequence and JPEG on this pinned environment.
    regenerated = 0
    for mask in read_json(output / "masks.json"):
        asset = next(a for a in assets if a["mask_id"] == mask["mask_id"])
        with Image.open(asset["source"]["source_path"]) as source:
            rgb = np.asarray(source.convert("RGB"))
        field = build_protection_window_contamination((rgb.shape[1], rgb.shape[0]), seed=mask["seed"], config=RECIPE)
        if not np.array_equal(field.alpha, np.load(output / mask["alpha_path"], allow_pickle=False)):
            raise ValueError("Seed/alpha reconstruction mismatch")
        generated = apply_protection_window_contamination(rgb, field)
        with Image.open(output / asset["synthetic_master"]["path"]) as image:
            if not np.array_equal(generated, np.asarray(image)):
                raise ValueError("Synthetic master is not reproducible")
        payload, _ = encode_jpeg(Image.fromarray(generated), 640, 60)
        if hashlib.sha256(payload).hexdigest() != asset["wire"]["sha256"]:
            raise ValueError("JPEG reproducibility mismatch")
        regenerated += 1
    return {"status": "PASS", "events": manifest["event_count"], "review_rows": len(rows),
            "jpeg_files_decoded_and_hashed": sum(a["wire"] is not None for a in assets) * 2, "fixed_fields_and_masters_reproduced": regenerated,
            "missing_camera_records_preserved": sum(a["wire"] is None for a in assets),
            "source_files_unchanged": len(before), "split_and_catalog_binding": "PASS",
            "formal_accuracy_utility": "NOT_MEASURED", "cross_camera_track_identity": "NOT_ESTABLISHED"}


def import_review(dataset, submission, output):
    if output.exists():
        raise FileExistsError(output)
    protocol = read_json(dataset / "reader_protocol.json")
    response = read_json(submission)
    if response.get("schema") != "e4_multicamera_reader_responses.v1" or response.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("Wrong schema/protocol binding")
    if not isinstance(response.get("reviewer"), str) or not response["reviewer"].strip():
        raise ValueError("Reviewer required")
    submitted = response.get("rows", [])
    ids = [r.get("row_id") for r in submitted]
    if len(ids) != len(set(ids)) or set(ids) - set(protocol["row_ids"]):
        raise ValueError("Unknown/duplicate review rows")
    completed = []
    for row in submitted:
        if row.get("decision") not in ("UNREVIEWED", "ACCEPTED"):
            raise ValueError("Invalid decision")
        if row["decision"] != "ACCEPTED":
            continue
        if row.get("review_profile") != "wire_640_q60" or set(row.get("views", {})) != set(CAMERAS):
            raise ValueError("Accepted review must use actual wire profile and all cameras")
        for camera, answers in row["views"].items():
            if answers.get("condition") not in CONDITIONS or answers.get("visibility") not in VISIBILITY:
                raise ValueError("Missing/invalid accepted camera answers")
        if row.get("additional_information") not in INFORMATION:
            raise ValueError("Invalid additional information answer")
        completed.append(row)
    output.mkdir(parents=True, exist_ok=False)
    exclusive_write_bytes(output / "submission.json", Path(submission).read_bytes())
    exclusive_write_jsonl(output / "reader_responses.jsonl", completed)
    exclusive_write_json(output / "review_summary.json", {"status": "COMPLETE" if len(completed) == len(protocol["row_ids"]) else "PARTIAL",
        "accepted_rows": len(completed), "expected_rows": len(protocol["row_ids"]),
        "protocol_sha256": protocol["protocol_sha256"], "formal_accuracy": None, "utility_gain": None,
        "claim_boundary": "Descriptive non-blinded review, no reference GT; not classification accuracy or PPO reward"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "validate", "import-review"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--submission", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.output)
    elif args.command == "validate":
        print(json.dumps(validate(args.output.resolve()), indent=2))
    else:
        if not args.dataset or not args.submission:
            parser.error("import-review requires --dataset and --submission")
        import_review(args.dataset.resolve(), args.submission.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
