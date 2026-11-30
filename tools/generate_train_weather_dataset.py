#!/usr/bin/env python3
"""Generate a no-clobber synthetic rain/snow dataset for all train sequences."""
from __future__ import annotations

import argparse, csv, json, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/"src") not in sys.path: sys.path.insert(0,str(ROOT/"src"))
from final_warning.config import load_project_config
from final_warning.data import build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, exclusive_write_jsonl, sha256_file
from occlusion.utils import save_png_no_clobber
from occlusion.weather_effects import apply_weather

FIELDS=("scene_id","split","frame_id","camera_frame","lidar_frame","camera_timestamp_ns",
        "lidar_timestamp_ns","sync_timestamp_ns","sync_span_ns","clean_rgb_path","lidar_path",
        "condition","weather_rgb_path","degradation_alpha_path","seed","frame_index",
        "source_record_sha256","weather_rgb_sha256","degradation_alpha_sha256")

def fingerprint(path:Path):
    s=path.stat(); return {"path":str(path),"size_bytes":s.st_size,"mtime_ns":s.st_mtime_ns,"sha256":sha256_file(path)}

def seed_for(global_seed:int,sequence:str,name:str):
    return int(content_sha256([global_seed,sequence,name])[:8],16)

def write_csv(path:Path, rows:list[dict]):
    stream=StringIO(newline=""); writer=csv.DictWriter(stream,fieldnames=FIELDS,lineterminator="\n")
    writer.writeheader(); writer.writerows(rows); exclusive_write_bytes(path,stream.getvalue().encode())

def panel(clean,rain,snow,sequence,frame):
    views=[]
    for image,label in ((clean,"CLEAN"),(rain,"RAIN HEAVY"),(snow,"SNOW HEAVY")):
        view=cv2.cvtColor(cv2.resize(image,(640,512),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
        cv2.rectangle(view,(0,0),(640,42),(18,18,18),-1)
        cv2.putText(view,label,(15,29),cv2.FONT_HERSHEY_SIMPLEX,.78,(255,255,255),2,cv2.LINE_AA)
        views.append(view)
    result=np.concatenate(views,axis=1)
    cv2.putText(result,f"{sequence}/{frame}",(15,500),cv2.FONT_HERSHEY_SIMPLEX,.65,(30,255,255),2,cv2.LINE_AA)
    ok,data=cv2.imencode(".png",result)
    if not ok: raise RuntimeError("panel encoding failed")
    return data.tobytes()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-config",default="configs/project_t7_successor.yaml")
    ap.add_argument("--config",default="configs/weather_train_sequences_v1.yaml")
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    cfg_path=Path(args.config).resolve(strict=True)
    cfg=yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("schema_version")!=1 or cfg.get("required_split")!="train":
        raise ValueError("full weather dataset requires schema v1 and train split")
    if cfg.get("sequence_policy")!="ALL_PROJECT_TRAIN_SEQUENCES":
        raise ValueError("sequence policy must be ALL_PROJECT_TRAIN_SEQUENCES")
    if cfg.get("frame_count")!="ALL_SYNCHRONIZED_TRAIN_FRAMES":
        raise ValueError("frame policy must select all synchronized train frames")
    if cfg.get("conditions") != ["rain_heavy","snow_heavy"]:
        raise ValueError("unexpected conditions")

    project=load_project_config(args.project_config)
    expected_sequences=tuple(cfg["expected_sequences"])
    configured_train=tuple(project.split_membership["train"])
    if set(expected_sequences)!=set(configured_train) or len(expected_sequences)!=len(configured_train):
        raise RuntimeError(f"config/project train sequence mismatch: {expected_sequences} vs {configured_train}")
    out=Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(out)
    if out==project.dataset_root or project.dataset_root in out.parents:
        raise ValueError("output inside source dataset")
    out.mkdir(parents=True)
    for d in ("images","alpha","previews","videos","reports","logs"):
        (out/d).mkdir()
    (out/".incomplete").touch()
    exclusive_write_bytes(out/"config.yaml",cfg_path.read_bytes())

    roster,split_summary=build_sync_roster(project)
    rows_by_sequence={sequence:[r for r in roster if r.sequence==sequence] for sequence in expected_sequences}
    if any(not rows for rows in rows_by_sequence.values()):
        raise RuntimeError("one or more train sequences have no synchronized pairs")
    if any(row.split!="train" for rows in rows_by_sequence.values() for row in rows):
        raise RuntimeError("non-train row entered weather generation")
    total=sum(len(rows) for rows in rows_by_sequence.values())
    if total!=int(cfg["expected_total_frames"]):
        raise RuntimeError(f"frozen train frame total mismatch: {total}")
    sequence_counts={sequence:len(rows) for sequence,rows in rows_by_sequence.items()}

    source_paths=sorted({
        Path(path).resolve(strict=True)
        for rows in rows_by_sequence.values()
        for row in rows
        for path in (row.camera_path,row.lidar_path)
    })
    before=[]
    for index,path in enumerate(source_paths,1):
        before.append(fingerprint(path))
        if index%500==0 or index==len(source_paths):
            print(f"source hash before: {index}/{len(source_paths)}",flush=True)
    exclusive_write_jsonl(out/"logs"/"source_inventory_before.jsonl",before)

    global_seed=int(cfg["global_seed"])
    seeds={
        sequence:{name:seed_for(global_seed,sequence,name) for name in cfg["conditions"]}
        for sequence in expected_sequences
    }
    size=tuple(map(int,cfg["video"]["size_wh"]))
    manifest=[]
    stats={name:[] for name in cfg["conditions"]}
    generated_counts={name:0 for name in cfg["conditions"]}
    completed=0
    preview_count=int(cfg["preview_frame_count_per_sequence"])

    for sequence in expected_sequences:
        rows=rows_by_sequence[sequence]
        preview_indices=sorted(set(map(int,np.rint(np.linspace(0,len(rows)-1,preview_count)))))
        if len(preview_indices)!=preview_count:
            raise RuntimeError(f"non-unique preview selection for {sequence}")
        preview_indices=set(preview_indices)
        (out/"previews"/sequence).mkdir(parents=True)
        writers={}
        for name in cfg["conditions"]:
            (out/"images"/name/sequence).mkdir(parents=True)
            (out/"alpha"/name/sequence).mkdir(parents=True)
            (out/"videos"/name).mkdir(parents=True,exist_ok=True)
            video_path=out/"videos"/name/f"{sequence}.mp4"
            writer=cv2.VideoWriter(str(video_path),cv2.VideoWriter_fourcc(*cfg["video"]["codec"]),
                                   float(cfg["video"]["fps"]),size)
            if not writer.isOpened():
                raise RuntimeError(f"video writer unavailable: {video_path}")
            writers[name]=writer
        executor=ThreadPoolExecutor(max_workers=len(cfg["conditions"]))
        try:
            for local_index,row in enumerate(rows):
                camera=Path(row.camera_path).resolve(strict=True)
                lidar=Path(row.lidar_path).resolve(strict=True)
                with Image.open(camera) as image:
                    if image.format!="PNG" or image.mode!="RGB" or image.size!=(1920,1536):
                        raise RuntimeError(f"unexpected camera format: {camera}")
                    clean=np.asarray(image,dtype=np.uint8)
                lidar_array=np.load(lidar,mmap_mode="r",allow_pickle=False)
                if lidar_array.dtype!=np.float32 or lidar_array.shape!=(131072,4):
                    raise RuntimeError(f"unexpected OS2 format: {lidar}")
                original=clean.copy()

                def build_condition(name):
                    weather,alpha,meta=apply_weather(
                        clean,name,sequence_seed=seeds[sequence][name],
                        frame_index=int(row.sync_frame),config=cfg[name],
                    )
                    image_path=out/"images"/name/sequence/camera.name
                    alpha_path=out/"alpha"/name/sequence/camera.name
                    save_png_no_clobber(image_path,weather)
                    save_png_no_clobber(alpha_path,np.rint(alpha*255).astype(np.uint8))
                    return (
                        name,weather,alpha,meta,image_path,alpha_path,
                        sha256_file(image_path),sha256_file(alpha_path),
                    )

                results={
                    result[0]:result
                    for result in executor.map(build_condition,cfg["conditions"])
                }
                if not np.array_equal(clean,original):
                    raise RuntimeError("source array mutated")
                generated={}
                for name in cfg["conditions"]:
                    _,weather,alpha,meta,image_path,alpha_path,image_sha,alpha_sha=results[name]
                    writers[name].write(cv2.resize(cv2.cvtColor(weather,cv2.COLOR_RGB2BGR),
                                                   size,interpolation=cv2.INTER_AREA))
                    generated[name]=weather
                    stats[name].append((float(alpha.mean()),float(np.percentile(alpha,95)),float(alpha.max())))
                    generated_counts[name]+=1
                    manifest.append({
                        "scene_id":row.sequence,"split":row.split,"frame_id":row.sync_frame,
                        "camera_frame":row.camera_frame,"lidar_frame":row.lidar_frame,
                        "camera_timestamp_ns":row.camera_timestamp_ns,
                        "lidar_timestamp_ns":row.lidar_timestamp_ns,
                        "sync_timestamp_ns":row.sync_timestamp_ns,"sync_span_ns":row.sync_span_ns,
                        "clean_rgb_path":str(camera),"lidar_path":str(lidar),"condition":name,
                        "weather_rgb_path":str(image_path),
                        "degradation_alpha_path":str(alpha_path),
                        "seed":meta["sequence_seed"],"frame_index":meta["frame_index"],
                        "source_record_sha256":row.record_sha256,
                        "weather_rgb_sha256":image_sha,
                        "degradation_alpha_sha256":alpha_sha,
                    })
                if local_index in preview_indices:
                    exclusive_write_bytes(
                        out/"previews"/sequence/f"panel_{row.sync_frame}.png",
                        panel(clean,generated["rain_heavy"],generated["snow_heavy"],
                              sequence,row.sync_frame),
                    )
                completed+=1
                if completed%25==0 or completed==total:
                    print(f"generated source frames: {completed}/{total}",flush=True)
        finally:
            executor.shutdown(wait=True)
            for writer in writers.values():
                writer.release()
        for name in cfg["conditions"]:
            video_path=out/"videos"/name/f"{sequence}.mp4"
            capture=cv2.VideoCapture(str(video_path))
            video_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            ok,_=capture.read()
            capture.release()
            if not ok or video_frames!=len(rows):
                raise RuntimeError(f"video verification failed: {video_path} frames={video_frames}")
        print(f"completed {sequence}: {len(rows)} frames",flush=True)

    expected_generated=total*len(cfg["conditions"])
    if len(manifest)!=expected_generated or any(v!=total for v in generated_counts.values()):
        raise RuntimeError("generated count mismatch")
    write_csv(out/"manifest.csv",manifest)

    comparisons=[]
    changed=[]
    for index,item in enumerate(before,1):
        after=fingerprint(Path(item["path"]))
        comparison={"path":item["path"],"before":item,"after":after,"unchanged":item==after}
        comparisons.append(comparison)
        if not comparison["unchanged"]:
            changed.append(comparison)
        if index%500==0 or index==len(before):
            print(f"source hash after: {index}/{len(before)}",flush=True)
    exclusive_write_jsonl(out/"logs"/"source_integrity_after.jsonl",comparisons)
    if changed:
        raise RuntimeError(f"source integrity failure: {len(changed)} changed files")

    alpha_stats={
        name:{
            "mean_alpha_mean":float(np.mean([x[0] for x in values])),
            "p95_alpha_mean":float(np.mean([x[1] for x in values])),
            "maximum_alpha":float(max(x[2] for x in values)),
        }
        for name,values in stats.items()
    }
    receipt={
        "schema_version":1,
        "artifact_type":"all_train_sequence_synthetic_weather_dataset",
        "status":"PASS_FULL_TRAIN_DATASET",
        "generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "sequences":list(expected_sequences),"split":"train",
        "sequence_frame_counts":sequence_counts,
        "synchronized_frame_count":total,
        "generated_image_count":len(manifest),
        "conditions":cfg["conditions"],"condition_seeds":seeds,
        "alpha_statistics":alpha_stats,
        "source_file_count_fingerprinted":len(source_paths),
        "surface_contamination_model":cfg.get("surface_contamination_model","NONE"),
        "source_changed_file_count":0,
        "lidar_copied":False,"lidar_modified":False,"camera_source_modified":False,
        "split_modified":False,
        "test_payload_access_count":0,"validation_payload_access_count":0,
        "gpu_used":False,
        "split_summary_logical_sha256":split_summary["logical_sha256"],
        "manifest_csv_sha256":sha256_file(out/"manifest.csv"),
        "claim_boundary":"Synthetic RGB appearance only; no LiDAR weather noise or real-weather performance claim.",
    }
    receipt["logical_sha256"]=content_sha256(receipt)
    exclusive_write_json(out/"manifest.json",receipt)
    report=f"""# Synthetic Rain/Snow Full Train Dataset v1

- Status: {receipt['status']}
- Train sequences: {len(expected_sequences)}
- Synchronized source frames: {total}
- Generated RGB images: {len(manifest)}
- Conditions: rain_heavy, snow_heavy
- Source files fingerprinted before/after: {len(source_paths)}
- Changed source files: 0
- Validation/test payload access: 0 / 0
- GPU used: no

Rain combines sequence-coherent window droplets, moving streaks, and haze.
Snow combines temporally coherent depth-varying flakes and haze.
OS2 is referenced and format-audited but is not copied or modified.
This is synthetic RGB training data, not a real-weather or LiDAR-weather performance claim.
"""
    exclusive_write_bytes(out/"reports"/"generation_report.md",report.encode("utf-8"))
    (out/".incomplete").unlink()
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
