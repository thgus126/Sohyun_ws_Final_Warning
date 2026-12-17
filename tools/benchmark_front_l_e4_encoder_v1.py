#!/usr/bin/env python3
"""Measure RGB-buffer resize+encoding separately from offline PNG access on train pilot clips."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image
from build_multicamera_e4_pilot import EVENTS,fingerprint
from run_multicamera_ns3_v1 import lines,write,digest,read

ROOT=Path(__file__).resolve().parents[1]

def build(output):
    if output.exists():raise FileExistsError(output)
    source=ROOT/'outputs/communication/train_front_l_e4_refresh_v1'
    if (source/'.incomplete').exists():raise ValueError('Finish materialization before measuring encoder')
    contract=read(source/'e4_contract.json')
    if contract['camera_id']!='front_l':raise ValueError('Only front_l can be benchmarked')
    plans=lines(source/'segment_plan.jsonl')
    chosen=[r for r in plans if r['availability']=='READY' and r['version']==1 and not r['partial_tail'] and
        r['camera_id']=='front_l' and (r['sequence'],r['event_id'].split('-')[-2]) in EVENTS]
    if len(chosen)!=4:raise ValueError('Expected 4 original front_l pilot clips')
    before={};receipts=[]
    for row in chosen:
        originals=[];decode_start=time.perf_counter_ns()
        for frame in row['frames']:
            p=Path(frame['source_path']);before[str(p)]=fingerprint(p)
            if before[str(p)]['sha256']!=frame['source_sha256']:raise ValueError('Source changed from plan')
            with Image.open(p) as image:originals.append(image.convert('RGB').copy())
        offline_load_ms=(time.perf_counter_ns()-decode_start)/1e6
        measured=[];warmup=None;encoded_hash=None
        with tempfile.TemporaryDirectory(prefix='front_l_e4_encoder_benchmark_') as tmp:
            for rep in range(4):
                target=Path(tmp)/f'{rep}.mp4';start=time.perf_counter_ns()
                w=min(contract['width'],originals[0].width);w-=w%2;h=round(originals[0].height*w/originals[0].width/2)*2
                cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
                    '-s',f'{w}x{h}','-r',str(row['nominal_fps']),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast',
                    '-crf',str(contract['crf']),'-threads','2','-pix_fmt','yuv420p','-g',str(row['nominal_fps']),'-keyint_min',str(row['nominal_fps']),
                    '-sc_threshold','0','-bf','0','-movflags','+faststart',str(target)]
                process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
                try:
                    for image in originals:process.stdin.write(image.resize((w,h),Image.Resampling.LANCZOS).tobytes())
                    process.stdin.close();err=process.stderr.read().decode();rc=process.wait()
                    if rc:raise RuntimeError(err)
                except BaseException:process.kill();process.wait();raise
                finally:process.stderr.close()
                elapsed=(time.perf_counter_ns()-start)/1e6;sha=digest(target)
                if encoded_hash is not None and sha!=encoded_hash:raise ValueError('Nondeterministic benchmark encoding')
                encoded_hash=sha
                if rep==0:warmup=elapsed
                else:measured.append(elapsed)
            receipts.append({'event_id':row['event_id'],'camera_id':row['camera_id'],'version':row['version'],
                'source_frame_paths':[f['source_path'] for f in row['frames']],
                'offline_png_load_ms':offline_load_ms,'warmup_ms':warmup,'measured_resize_encode_ms':measured,
                'payload_sha256':encoded_hash,'payload_bytes':target.stat().st_size})
        print({'benchmark_camera':row['camera_id'],'event':row['event_id'],'measured_ms':measured},flush=True)
    after={p:fingerprint(p) for p in before}
    if before!=after:raise ValueError('Benchmark sources changed')
    values=[x for r in receipts for x in r['measured_resize_encode_ms']]
    output.mkdir(parents=True)
    write(output/'benchmark.json',{'schema':'front_l_e4_rgb_buffer_encoder_profile.v1','receipts':receipts,
        'profile_p95_ms':float(np.percentile(values,95)),'profile_median_ms':float(np.median(values)),
        'samples':len(values),'pilot_clips':len(receipts),'warmup_per_clip':1,'measured_repetitions':3,
        'assumption':'RGB frames already acquired in memory; resize and encoder startup/encode measured; disk PNG loading excluded',
        'scope':'TRAIN_PILOT_PROFILE_NOT_PER_SEGMENT_LATENCY_GUARANTEE; runtime profile is a scenario assumption',
        'before':before,'after':after,'changed_sources':0,'gpu_used':False})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.output.resolve())
