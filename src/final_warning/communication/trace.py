"""Export immutable perception.v1 rows into edge_comm.v1 payload events."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image
import yaml

from final_warning.io_utils import (
    canonical_json_bytes,
    content_sha256,
    exclusive_write_bytes,
    sha256_bytes,
    sha256_file,
)

from .contract import EDGE_SCHEMA_ID, validate_edge_record, validate_unique_message_ids


def load_communication_config(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != EDGE_SCHEMA_ID:
        raise ValueError("communication config must declare edge_comm.v1")
    return value


def _message_id(value: str) -> str:
    return f"msg-{sha256_bytes(value.encode('utf-8'))[:24]}"


def _file_descriptor(path: str | Path) -> dict[str, Any]:
    target = Path(path).resolve(strict=True)
    return {
        "path": str(target),
        "byte_size": int(target.stat().st_size),
        "sha256": sha256_file(target),
    }


def _write_payload(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    exclusive_write_bytes(path, canonical_json_bytes(value))
    return _file_descriptor(path)


def _source_evidence(record: Mapping[str, Any], kind: str) -> Mapping[str, Any]:
    matches = [item for item in record.get("evidence", []) if item.get("kind") == kind]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {kind}, found {len(matches)}")
    item = matches[0]
    if item.get("generation_status") != "REFERENCED_EXISTING":
        raise ValueError(f"source evidence is not available: {kind}")
    return item


def _occupancy(record: Mapping[str, Any]) -> str:
    warnings = record.get("warnings", [])
    if any(item.get("reason") == "CORE_RISK_ZONE_INTRUSION" for item in warnings):
        return "SOURCE_DIAGNOSTIC_OCCUPIED"
    if record.get("status", {}).get("frame_status") in {
        "INPUT_FAILURE", "INSUFFICIENT_SENSOR_AVAILABILITY",
    }:
        return "OBSERVATION_INSUFFICIENT"
    return "NO_SOURCE_INTRUSION_WARNING"


def _frame_state(record: Mapping[str, Any], *, state_version: int, important_change: bool) -> dict[str, Any]:
    warnings = list(record.get("warnings", []))
    alarm_on = any(item.get("alarm") == "ON" for item in warnings)
    objects = list(record.get("objects", []))
    labels = [str(item.get("classification", {}).get("label", "UNKNOWN")) for item in objects]
    sensors = record.get("sensors", {})
    camera = sensors.get("front_l", {})
    lidar = sensors.get("os2", {})
    return {
        "geometry_usage": "SOURCE_DIAGNOSTIC_PRIORITY_ONLY",
        "risk_level": "SOURCE_DIAGNOSTIC_PRIORITY" if alarm_on else "ROUTINE_DIAGNOSTIC",
        "occupancy": _occupancy(record),
        "alarm_on": alarm_on,
        "important_state_change": bool(important_change),
        "object_count": len(objects),
        "unknown_present": any(label in {"UNKNOWN", "UNKNOWN_OBSTACLE"} for label in labels),
        "camera_available": camera.get("input_status") == "PRESENT",
        "camera_availability_score": camera.get("availability_score"),
        "lidar_available": lidar.get("input_status") == "PRESENT",
        "lidar_availability_score": lidar.get("availability_score"),
        "state_version": int(state_version),
        "frame_status": record.get("status", {}).get("frame_status", "UNKNOWN"),
    }


def _object_summary(obj: Mapping[str, Any]) -> dict[str, Any]:
    geometry = obj.get("geometry", {})
    return {
        "object_id": obj.get("detection_id"),
        "class": obj.get("classification", {}).get("label", "UNKNOWN"),
        "classification_path": obj.get("classification", {}).get("path", "UNKNOWN"),
        "position_os2_m": geometry.get("observed_center_m"),
        "extent_m": geometry.get("estimated_extent_m"),
        "range_m": geometry.get("radial_range_m"),
        "raw_lidar_support_point_count": geometry.get("raw_lidar_support_point_count"),
        "zone": obj.get("zone"),
    }


def _render_rgb_variant(source: Path, output: Path, *, max_width: int, jpeg_quality: int) -> dict[str, Any]:
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        if rgb.width > max_width:
            height = max(1, int(round(rgb.height * max_width / rgb.width)))
            rgb = rgb.resize((max_width, height), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        rgb.save(
            buffer,
            format="JPEG",
            quality=int(jpeg_quality),
            optimize=False,
            progressive=False,
            subsampling=2,
        )
    exclusive_write_bytes(output, buffer.getvalue())
    return _file_descriptor(output)


def _payload_record(
    *,
    run_id: str,
    source_record: Mapping[str, Any],
    event_id: str,
    object_id: str | None,
    object_ids: Sequence[str],
    t_obs_ms: float,
    t_ready_ms: float,
    ready_status: str,
    frame_state: Mapping[str, Any],
    payload_type: str,
    quality: str | None,
    descriptor: Mapping[str, Any],
    deadline_ms: float,
    ttl_ms: float,
    source_perception_sha256: str,
    source_row_sha256: str,
    required_compute_units: float | None,
) -> dict[str, Any]:
    identity = source_record["identity"]
    payload_key = payload_type if quality is None else f"{payload_type}_{quality}"
    payload_id = f"{event_id}:{payload_key}"
    record = {
        "schema": EDGE_SCHEMA_ID,
        "message_type": "PERCEPTION_PAYLOAD",
        "message_id": _message_id(f"{run_id}:{payload_id}"),
        "correlation_id": event_id,
        "identity": {
            "run_id": run_id,
            "scene_id": str(identity["scene_id"]),
            "frame_id": str(identity["frame_id"]),
        },
        "event_id": event_id,
        "object_id": object_id,
        "object_ids": list(object_ids),
        "time": {
            "t_obs_ms": float(t_obs_ms),
            "t_ready_ms": float(t_ready_ms),
            "time_basis": "SCENE_RELATIVE_FROM_FIRST_SYNC_TIMESTAMP",
            "ready_time_status": ready_status,
            "source_sync_timestamp_ns": source_record["observation_time"]["sync_timestamp_ns"],
        },
        "layer": "APPLICATION",
        "payload_type": payload_type,
        "risk_level": frame_state["risk_level"],
        "occupancy": frame_state["occupancy"],
        "camera_available": frame_state["camera_available"],
        "lidar_available": frame_state["lidar_available"],
        "state_version": frame_state["state_version"],
        "payload_size_bytes": int(descriptor["byte_size"]),
        "deadline_ms": float(deadline_ms),
        "ttl_ms": float(ttl_ms),
        "evidence_path": str(descriptor["path"]),
        "perception_ref": {
            "schema": "perception.v1",
            "perception_jsonl_sha256": source_perception_sha256,
            "source_row_sha256": source_row_sha256,
        },
        "perception_state": dict(frame_state),
        "payload": {
            "payload_id": payload_id,
            "payload_type": payload_type,
            "quality": quality,
            "payload_size_bytes": int(descriptor["byte_size"]),
            "deadline_ms": float(deadline_ms),
            "ttl_ms": float(ttl_ms),
            "state_version": int(frame_state["state_version"]),
            "mandatory_candidate": payload_type == "P0_ALERT_SUMMARY",
            "evidence_paths": [dict(descriptor)],
        },
        "task": None if required_compute_units is None else {
            "task_type": "SECONDARY_VERIFICATION",
            "input_size_bytes": int(descriptor["byte_size"]),
            "required_compute_units": float(required_compute_units),
            "workload_status": "DRAFT_EXPLICIT_SIMULATION_ASSUMPTION",
        },
    }
    validate_edge_record(record, check_files=True)
    return record


def export_perception_events(
    *,
    perception_rows: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    run_id: str,
    config: Mapping[str, Any],
    source_perception_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output = Path(output_dir)
    payload_root = output / "payloads"
    payload_root.mkdir(parents=True, exist_ok=False)
    if not perception_rows:
        raise ValueError("no perception rows")

    scene_anchors: dict[str, int] = {}
    scene_versions: dict[str, int] = {}
    prior_signatures: dict[str, tuple[Any, ...]] = {}
    rows: list[dict[str, Any]] = []
    original_digests = [content_sha256(row) for row in perception_rows]
    payload_cfg = config["payloads"]
    mec_cfg = config["mec"]

    for source_index, source in enumerate(perception_rows):
        identity = source["identity"]
        scene = str(identity["scene_id"])
        frame = str(identity["frame_id"])
        sync_ns = int(source["observation_time"]["sync_timestamp_ns"])
        scene_anchors.setdefault(scene, sync_ns)
        t_obs_ms = (sync_ns - scene_anchors[scene]) / 1_000_000.0
        latency = source.get("processing", {}).get("perception_pipeline_ms")
        if latency is None:
            t_ready_ms = t_obs_ms
            ready_status = "SOURCE_LATENCY_NOT_RECORDED_ASSUMED_ZERO_FOR_OFFLINE_SCHEDULING"
        else:
            t_ready_ms = t_obs_ms + float(latency)
            ready_status = "MEASURED_SOURCE_PERCEPTION_LATENCY"

        occupancy = _occupancy(source)
        signature = (
            occupancy,
            source.get("status", {}).get("frame_status"),
            source.get("sensors", {}).get("front_l", {}).get("input_status"),
            source.get("sensors", {}).get("os2", {}).get("input_status"),
        )
        important_change = scene not in prior_signatures or prior_signatures[scene] != signature
        prior_signatures[scene] = signature
        scene_versions[scene] = scene_versions.get(scene, 0) + 1
        state_version = scene_versions[scene]
        frame_state = _frame_state(source, state_version=state_version, important_change=important_change)
        event_id = f"{scene}:{frame}"
        warnings = list(source.get("warnings", []))
        primary_object_id = next((str(item["object_id"]) for item in warnings if item.get("object_id")), None)
        objects = list(source.get("objects", []))
        object_ids = [str(item["detection_id"]) for item in objects]
        by_id = {str(item["detection_id"]): item for item in objects}
        key_objects = [_object_summary(by_id[value]) for value in object_ids if value in {
            str(item.get("object_id")) for item in warnings
        }]
        p0_value = {
            "schema": "application_payload.p0.v1",
            "event_id": event_id,
            "frame_id": frame,
            "source_sync_timestamp_ns": sync_ns,
            "risk_level": frame_state["risk_level"],
            "occupancy": frame_state["occupancy"],
            "alarm_on": frame_state["alarm_on"],
            "important_state_change": frame_state["important_state_change"],
            "key_objects": key_objects,
            "state_version": state_version,
        }
        p1_value = {
            "schema": "application_payload.p1.v1",
            "event_id": event_id,
            "frame_id": frame,
            "source_sync_timestamp_ns": sync_ns,
            "sensor_availability": {
                "camera_available": frame_state["camera_available"],
                "camera_score": frame_state["camera_availability_score"],
                "lidar_available": frame_state["lidar_available"],
                "lidar_score": frame_state["lidar_availability_score"],
            },
            "objects": [_object_summary(item) for item in objects],
            "state_version": state_version,
        }
        frame_dir = payload_root / scene / frame
        frame_dir.mkdir(parents=True, exist_ok=False)
        p0_descriptor = _write_payload(frame_dir / "p0_alert_summary.json", p0_value)
        p1_descriptor = _write_payload(frame_dir / "p1_object_metadata.json", p1_value)

        camera_evidence = _source_evidence(source, "SOURCE_IMAGE_REFERENCE")
        lidar_evidence = _source_evidence(source, "SOURCE_POINT_CLOUD_REFERENCE")
        camera_path = Path(str(camera_evidence["path"]))
        lidar_path = Path(str(lidar_evidence["path"]))
        p2_cfg = payload_cfg["P2_RGB_EVIDENCE"]
        low_cfg = p2_cfg["qualities"]["LOW"]
        medium_cfg = p2_cfg["qualities"]["MEDIUM"]
        p2_descriptors = {
            "LOW": _render_rgb_variant(
                camera_path, frame_dir / "p2_rgb_low.jpg",
                max_width=int(low_cfg["max_width"]), jpeg_quality=int(low_cfg["jpeg_quality"]),
            ),
            "MEDIUM": _render_rgb_variant(
                camera_path, frame_dir / "p2_rgb_medium.jpg",
                max_width=int(medium_cfg["max_width"]), jpeg_quality=int(medium_cfg["jpeg_quality"]),
            ),
            "HIGH": _file_descriptor(camera_path),
        }
        p3_descriptor = _file_descriptor(lidar_path)

        workload_base = float(mec_cfg["workload_base_units"])
        workload_per_byte = float(mec_cfg["workload_units_per_input_byte"])
        candidates = [
            ("P0_ALERT_SUMMARY", None, p0_descriptor, payload_cfg["P0_ALERT_SUMMARY"], None),
            ("P1_OBJECT_METADATA", None, p1_descriptor, payload_cfg["P1_OBJECT_METADATA"], p1_descriptor["byte_size"]),
            *[
                ("P2_RGB_EVIDENCE", quality, descriptor, p2_cfg, descriptor["byte_size"])
                for quality, descriptor in p2_descriptors.items()
            ],
            ("P3_LIDAR_EVIDENCE", None, p3_descriptor, payload_cfg["P3_LIDAR_EVIDENCE"], p3_descriptor["byte_size"]),
        ]
        source_row_sha = content_sha256(source)
        for payload_type, quality, descriptor, deadline_cfg, work_bytes in candidates:
            required = None if work_bytes is None else workload_base + workload_per_byte * int(work_bytes)
            rows.append(_payload_record(
                run_id=run_id,
                source_record=source,
                event_id=event_id,
                object_id=primary_object_id,
                object_ids=object_ids,
                t_obs_ms=t_obs_ms,
                t_ready_ms=t_ready_ms,
                ready_status=ready_status,
                frame_state=frame_state,
                payload_type=payload_type,
                quality=quality,
                descriptor=descriptor,
                deadline_ms=float(deadline_cfg["deadline_ms"]),
                ttl_ms=float(deadline_cfg["ttl_ms"]),
                source_perception_sha256=source_perception_sha256,
                source_row_sha256=source_row_sha,
                required_compute_units=required,
            ))

        if content_sha256(source) != original_digests[source_index]:
            raise RuntimeError("trace exporter mutated a perception record")

    validate_unique_message_ids(rows)
    for row in rows:
        validate_edge_record(row, check_files=True)
    summary = {
        "frame_count": len(perception_rows),
        "event_count": len(rows),
        "scene_anchors_ns": scene_anchors,
        "payload_counts": {
            kind: sum(row["payload_type"] == kind for row in rows)
            for kind in ("P0_ALERT_SUMMARY", "P1_OBJECT_METADATA", "P2_RGB_EVIDENCE", "P3_LIDAR_EVIDENCE")
        },
        "source_rows_unchanged": all(
            content_sha256(row) == digest for row, digest in zip(perception_rows, original_digests, strict=True)
        ),
        "source_perception_sha256": source_perception_sha256,
        "profile_p4_definition": [
            "P0_ALERT_SUMMARY", "P1_OBJECT_METADATA", "P2_RGB_EVIDENCE_HIGH", "P3_LIDAR_EVIDENCE",
        ],
    }
    return rows, summary
