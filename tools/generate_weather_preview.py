#!/usr/bin/env python3
"""Generate a no-clobber train-only synthetic rain/snow preview."""
from __future__ import annotations

import argparse, csv, json, sys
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
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from occlusion.utils import save_png_no_clobber
from occlusion.weather_effects import apply_weather

FIELDS=("scene_id","split","frame_id","camera_frame","lidar_frame","camera_timestamp_ns",
        "lidar_timestamp_ns","sync_timestamp_ns","sync_span_ns","clean_rgb_path","lidar_path",
        "condition","weather_rgb_path","degradation_alpha_path","seed","frame_index",
        "source_record_sha256","weather_rgb_sha256","degradation_alpha_sha256")

def fingerprint(path:Path):
    s=path.stat(); return {"path":str(path),"size_bytes":s.st_size,"mtime_ns":s.st_mtime_ns,"sha256":sha256_file(path)}

def seed_for(global_seed:int,name:str):
    return int(content_sha256([global_seed,"0807_1",name])[:8],16)

def write_csv(path:Path, rows:list[dict]):
    stream=StringIO(newline=""); writer=csv.DictWriter(stream,fieldnames=FIELDS,lineterminator="\n")
    writer.writeheader(); writer.writerows(rows); exclusive_write_bytes(path,stream.getvalue().encode())

def panel(clean,rain,snow,frame):
    views=[]
    for image,label in ((clean,"CLEAN"),(rain,"RAIN HEAVY"),(snow,"SNOW HEAVY")):
        view=cv2.cvtColor(cv2.resize(image,(640,512),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2BGR)
        cv2.rectangle(view,(0,0),(640,42),(18,18,18),-1)
        cv2.putText(view,label,(15,29),cv2.FONT_HERSHEY_SIMPLEX,.78,(255,255,255),2,cv2.LINE_AA)
        views.append(view)
    result=np.concatenate(views,axis=1)
    cv2.putText(result,f"0807_1/{frame}",(15,500),cv2.FONT_HERSHEY_SIMPLEX,.65,(30,255,255),2,cv2.LINE_AA)
    ok,data=cv2.imencode(".png",result)
    if not ok: raise RuntimeError("panel encoding failed")
    return data.tobytes()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--project-config",default="configs/project_t7_successor.yaml")
    ap.add_argument("--config",default="configs/weather_0807_1_preview_v1.yaml"); ap.add_argument("--output",required=True)
    args=ap.parse_args(); cfg_path=Path(args.config).resolve(strict=True); cfg=yaml.safe_load(cfg_path.read_text())
    if cfg.get("schema_version")!=1 or cfg.get("sequence")!="0807_1" or cfg.get("required_split")!="train":
        raise ValueError("preview is frozen to train sequence 0807_1")
    if cfg.get("conditions") != ["rain_heavy","snow_heavy"]: raise ValueError("unexpected conditions")
    project=load_project_config(args.project_config); out=Path(args.output).resolve()
    if out.exists(): raise FileExistsError(out)
    if out==project.dataset_root or project.dataset_root in out.parents: raise ValueError("output inside source dataset")
    out.mkdir(parents=True)
    for d in ("images","alpha","previews","videos","reports"): (out/d).mkdir()
    (out/".incomplete").touch(); exclusive_write_bytes(out/"config.yaml",cfg_path.read_bytes())
    roster,split_summary=build_sync_roster(project); rows=[r for r in roster if r.sequence=="0807_1"]
    if len(rows)!=460 or any(r.split!="train" for r in rows): raise RuntimeError("frozen roster mismatch")
    indices=sorted(set(map(int,np.rint(np.linspace(0,len(rows)-1,int(cfg["frame_count"]))))))
    if len(indices)!=int(cfg["frame_count"]): raise RuntimeError("non-unique preview selection")
    selected=[rows[i] for i in indices]
    source_paths=sorted({Path(p).resolve(strict=True) for r in selected for p in (r.camera_path,r.lidar_path)})
    before=[fingerprint(p) for p in source_paths]
    seeds={name:seed_for(int(cfg["global_seed"]),name) for name in cfg["conditions"]}
    size=tuple(map(int,cfg["video"]["size_wh"])); writers={}
    for name in cfg["conditions"]:
        (out/"images"/name).mkdir(parents=True); (out/"alpha"/name).mkdir(parents=True)
        writer=cv2.VideoWriter(str(out/"videos"/f"{name}.mp4"),cv2.VideoWriter_fourcc(*cfg["video"]["codec"]),float(cfg["video"]["fps"]),size)
        if not writer.isOpened(): raise RuntimeError("video writer unavailable")
        writers[name]=writer
    manifest=[]; stats={name:[] for name in cfg["conditions"]}
    try:
        for row in selected:
            camera=Path(row.camera_path).resolve(strict=True); lidar=Path(row.lidar_path).resolve(strict=True)
            with Image.open(camera) as image: clean=np.asarray(image.convert("RGB"),dtype=np.uint8)
            original=clean.copy(); generated={}
            for name in cfg["conditions"]:
                weather,alpha,meta=apply_weather(clean,name,sequence_seed=seeds[name],frame_index=int(row.sync_frame),config=cfg[name])
                if not np.array_equal(clean,original): raise RuntimeError("source array mutated")
                image_path=out/"images"/name/camera.name; alpha_path=out/"alpha"/name/camera.name
                save_png_no_clobber(image_path,weather); save_png_no_clobber(alpha_path,np.rint(alpha*255).astype(np.uint8))
                writers[name].write(cv2.resize(cv2.cvtColor(weather,cv2.COLOR_RGB2BGR),size,interpolation=cv2.INTER_AREA))
                generated[name]=weather; stats[name].append((float(alpha.mean()),float(np.percentile(alpha,95)),float(alpha.max())))
                manifest.append({"scene_id":row.sequence,"split":row.split,"frame_id":row.sync_frame,
                    "camera_frame":row.camera_frame,"lidar_frame":row.lidar_frame,
                    "camera_timestamp_ns":row.camera_timestamp_ns,"lidar_timestamp_ns":row.lidar_timestamp_ns,
                    "sync_timestamp_ns":row.sync_timestamp_ns,"sync_span_ns":row.sync_span_ns,
                    "clean_rgb_path":str(camera),"lidar_path":str(lidar),"condition":name,
                    "weather_rgb_path":str(image_path),"degradation_alpha_path":str(alpha_path),
                    "seed":meta["sequence_seed"],"frame_index":meta["frame_index"],
                    "source_record_sha256":row.record_sha256,"weather_rgb_sha256":sha256_file(image_path),
                    "degradation_alpha_sha256":sha256_file(alpha_path)})
            exclusive_write_bytes(out/"previews"/f"panel_{row.sync_frame}.png",panel(clean,generated["rain_heavy"],generated["snow_heavy"],row.sync_frame))
    finally:
        for writer in writers.values(): writer.release()
    after=[fingerprint(p) for p in source_paths]
    if before!=after: raise RuntimeError("source integrity failure")
    write_csv(out/"manifest.csv",manifest)
    alpha_stats={name:{"mean_alpha_mean":float(np.mean([x[0] for x in values])),
                       "p95_alpha_mean":float(np.mean([x[1] for x in values])),
                       "maximum_alpha":float(max(x[2] for x in values))} for name,values in stats.items()}
    receipt={"schema_version":1,"artifact_type":"train_only_synthetic_weather_preview",
        "status":"PASS_PREVIEW_REQUIRES_HUMAN_VISUAL_REVIEW","generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "sequence":"0807_1","split":"train","selected_frame_count":len(selected),
        "generated_image_count":len(manifest),"conditions":cfg["conditions"],"condition_seeds":seeds,
        "surface_contamination_model":cfg.get("surface_contamination_model","NONE"),
        "selection_indices":indices,"alpha_statistics":alpha_stats,"source_file_count_fingerprinted":len(source_paths),
        "source_changed_file_count":0,"lidar_copied":False,"lidar_modified":False,"camera_source_modified":False,
        "split_modified":False,"test_payload_access_count":0,"validation_payload_access_count":0,
        "split_summary_logical_sha256":split_summary["logical_sha256"],"manifest_csv_sha256":sha256_file(out/"manifest.csv"),
        "claim_boundary":"Synthetic RGB appearance only; no LiDAR weather noise or real-weather performance claim."}
    receipt["logical_sha256"]=content_sha256(receipt); exclusive_write_json(out/"manifest.json",receipt)
    report=f"""# Synthetic Rain/Snow Preview v1\n\n- Status: `{receipt['status']}`\n- Sequence/split: `0807_1` / `train`\n- Selected frames: {len(selected)}\n- Generated images: {len(manifest)}\n- Source changed files: 0\n- Validation/test payload access: 0 / 0\n\nRain combines fixed window droplets, moving streaks and haze. Snow combines depth-varying moving flakes and haze. LiDAR is referenced but not copied or modified. Visually review this pilot before full generation.\n"""
    exclusive_write_bytes(out/"reports"/"generation_report.md",report.encode()); (out/".incomplete").unlink()
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
