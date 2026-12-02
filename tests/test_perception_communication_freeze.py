import csv
import hashlib
import json

import pytest

from final_warning.communication.freeze_v1 import (
    BUNDLE_SCHEMA,
    CATALOG_SCHEMA,
    DEADLINE_SOURCE,
    ROLES,
    TIME_BASIS,
    validate_bundle,
    validate_catalog,
)


def _catalog(tmp_path):
    rows = []
    for index, (evidence_id, role) in enumerate(ROLES.items()):
        payload = tmp_path / f"{evidence_id}.bin"
        payload.write_bytes(bytes([index + 1]))
        rows.append({
            "evidence_id": evidence_id,
            "version": 1,
            "evidence_key": f"{evidence_id}@1",
            "ready_time_ms": 1000.0 + index,
            "status": "READY",
            "selection_role": role,
            "actual_bytes": 1,
            "format": "TEST",
            "codec_dependencies": [],
            "supersedes_evidence_key": None,
            "artifact": {
                "path": payload.name,
                "byte_size": 1,
                "sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
            },
        })
    return {
        "schema": CATALOG_SCHEMA,
        "time": {
            "time_basis": TIME_BASIS,
            "trigger_time_ms": 1000.0,
            "decision_time_ms": None,
            "deadline_source": DEADLINE_SOURCE,
            "verification_deadline_time_ms": None,
            "deadline_status": "PENDING_NS3_RUNTIME_RESOLUTION",
        },
        "evidence_versions": rows,
    }


def test_frozen_catalog_requires_runtime_deadline_and_independent_e3(tmp_path):
    catalog = _catalog(tmp_path)
    validate_catalog(catalog, tmp_path)
    invalid = json.loads(json.dumps(catalog))
    invalid["time"]["verification_deadline_time_ms"] = 12000.0
    with pytest.raises(ValueError, match="fixed deadline"):
        validate_catalog(invalid, tmp_path)
    invalid = json.loads(json.dumps(catalog))
    invalid["evidence_versions"][3]["codec_dependencies"] = [{"evidence_key": "E2@1"}]
    with pytest.raises(ValueError, match="standalone"):
        validate_catalog(invalid, tmp_path)


def test_transfer_bundle_hash_and_empty_deadline_validation(tmp_path):
    catalog = _catalog(tmp_path)
    (tmp_path / "evidence_catalog.jsonl").write_text(json.dumps(catalog) + "\n")
    (tmp_path / "scenario_requirements.json").write_text(json.dumps({
        "deadline_source": DEADLINE_SOURCE,
        "required_runtime_inputs": ["train_speed_mps"],
    }))
    with (tmp_path / "ns3_candidate_arrivals.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "evidence_key", "verification_deadline_time_ms", "deadline_source"
        ])
        writer.writeheader()
        for row in catalog["evidence_versions"]:
            writer.writerow({
                "evidence_key": row["evidence_key"],
                "verification_deadline_time_ms": "",
                "deadline_source": DEADLINE_SOURCE,
            })
    files = {}
    for path in tmp_path.iterdir():
        if path.is_file():
            files[path.name] = {
                "byte_size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "time_basis": TIME_BASIS,
        "deadline_source": DEADLINE_SOURCE,
        "models_attached": False,
        "production_eligible": False,
        "files": files,
    }
    (tmp_path / "run_manifest.json").write_text(json.dumps(manifest))
    assert validate_bundle(tmp_path)["status"] == "PASS"
