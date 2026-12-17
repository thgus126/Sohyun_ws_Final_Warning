#!/usr/bin/env python3
"""Train-only E4: independent one-second multicamera video updates, no source writes."""
from __future__ import annotations
import argparse
from collections import Counter
import html
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parents[1]
from build_multicamera_e4_pilot import CAMERAS, image_index, fingerprint
from build_train_multicamera_e4_dataset import bind_views
from run_multicamera_ns3_v1 import read, lines, write, write_lines, write_csv, digest

def windows(rows, trigger_ns, period_ns):
    """Assign jittered 10Hz observations to nominal slots; never add/duplicate frames."""
    if not rows or period_ns<=0:raise ValueError('Empty or invalid source clock')
    per_second=round(1e9/period_ns)
    if abs(per_second*period_ns-1e9)>1e7:raise ValueError('Non-integer source rate requires another timing contract')
    slots=[]
    for row in rows:
        delta=row['raw_timestamps_ns']['front_l']-trigger_ns
        slot=round(delta/period_ns)
        if abs(delta-slot*period_ns)>period_ns*.35:raise ValueError('Source jitter too large for nominal frame slots')
        slots.append(slot)
    if slots[0]!=0 or any(b<=a for a,b in zip(slots,slots[1:])):raise ValueError('Duplicate/reversed source slots')
    result=[]
    for block in range(slots[-1]//per_second+1):
        start_slot=block*per_second;end_slot=min((block+1)*per_second,slots[-1]+1)
        selected=[r for r,s in zip(rows,slots) if start_slot<=s<end_slot]
        selected_slots=[s for s in slots if start_slot<=s<end_slot]
        result.append({'version':block+1,'window_start_offset_ms':block*1000.,
            'window_end_offset_ms':block*1000.+(end_slot-start_slot)*1000./per_second,
            'expected_frames':end_slot-start_slot,'source_slots':selected_slots,
            'missing_slots':sorted(set(range(start_slot,end_slot))-set(selected_slots)),
            'partial_tail':end_slot-start_slot<per_second,'nominal_fps':per_second,'rows':selected})
    return result

def encode(frames, target, fps, width, crf):
    if target.exists():raise FileExistsError(target)
    if len(frames)<2:raise ValueError('Do not turn one still into a video')
    target.parent.mkdir(parents=True,exist_ok=True)
    first=Path(frames[0]['source_path'])
    with Image.open(first) as im:
        w=min(width,im.width);w-=w%2;h=round(im.height*w/im.width/2)*2
    command=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n',
        '-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0',
        '-an','-c:v','libx264','-preset','veryfast','-crf',str(crf),'-threads','2',
        '-pix_fmt','yuv420p','-g',str(fps),'-keyint_min',str(fps),'-sc_threshold','0',
        '-bf','0','-movflags','+faststart',str(target)]
    started=time.perf_counter_ns()
    process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    try:
        for frame in frames:
            with Image.open(frame['source_path']) as im:
                if im.format!='PNG':raise ValueError('Unexpected source image format')
                rgb=im.convert('RGB').resize((w,h),Image.Resampling.LANCZOS)
                process.stdin.write(rgb.tobytes())
        process.stdin.close()
        error=process.stderr.read().decode();returncode=process.wait()
        if returncode:raise RuntimeError(f'ffmpeg failed: {error}')
    except BaseException:
        process.kill();process.wait();raise
    finally:
        process.stderr.close()
    elapsed=(time.perf_counter_ns()-started)/1e6
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-count_frames','-show_streams','-show_frames','-show_entries',
        'stream=codec_name,width,height,nb_read_frames,duration:frame=key_frame,pict_type',
        '-of','json',str(target)]))
    stream=probe['streams'][0]
    if stream['codec_name']!='h264' or int(stream['nb_read_frames'])!=len(frames):raise ValueError('Encoded frames missing or repeated')
    if probe['frames'][0]['key_frame']!=1:raise ValueError('Segment not independently decodable')
    if abs(float(stream['duration'])-len(frames)/fps)>0.002:raise ValueError('Unexpected playback duration')
    return {'bytes':target.stat().st_size,'sha256':digest(target),'frame_count':len(frames),
        'width':w,'height':h,'fps':fps,'duration_ms':float(stream['duration'])*1000,
        'decode_resize_encode_ms':elapsed,'first_frame_keyframe':True,'codec_dependencies':[],
        'codec':'H264_YUV420P_INDEPENDENT_MP4','crf':crf,'preset':'veryfast','threads':2,
        'timing_measurement':'SINGLE_CPU_PASS_WITH_PNG_DECODE_RESIZE_PIPE_STARTUP_ENCODING; NOT ON_DEVICE_BENCHMARK'}

def build(output,width=1280,crf=20):
    output=output.resolve()
    if output.exists():raise FileExistsError(output)
    config_path=ROOT/'configs/project_t7_successor.yaml';config=yaml.safe_load(config_path.read_text())
    dataset=Path(config['paths']['dataset_root']).resolve(strict=True)
    if dataset==output or dataset in output.parents or output in dataset.parents:raise ValueError('Source/output overlap')
    events_path=ROOT/'outputs/communication/train_multi_event_communication_dataset_v2/events.jsonl'
    events=lines(events_path)
    if len(events)!=30 or any(e['split']!='train' for e in events):raise ValueError('Frozen 30 train events required')
    before={};planned=[];audit=[]
    def remember(path):
        path=Path(path).resolve(strict=True)
        if str(path) not in before:before[str(path)]=fingerprint(path)
    for p in (config_path,events_path,Path(__file__),ROOT/'tools/build_train_multicamera_e4_dataset.py',ROOT/'tools/build_multicamera_e4_pilot.py'):
        remember(p)
    for seq in sorted({e['sequence'] for e in events}):
        if seq not in config['split']['train_sequences']:raise PermissionError('Non-train sequence')
        bp=dataset/seq/'_time_sync_front_l_v1/sync_metadata.json';mp=dataset/seq/'_time_sync_v2/sync_metadata.json'
        remember(bp);remember(mp);base=read(bp);multi=read(mp)
        if base['status']!='success' or multi['status']!='success':raise ValueError('Invalid sync metadata')
        if base['sequence']!=seq or multi['bag_name']!=seq:raise ValueError('Sequence binding mismatch')
        stamps=[x['raw_timestamps_ns']['front_l'] for x in base['matches']]
        period=statistics.median(b-a for a,b in zip(stamps,stamps[1:]))
        indexes={c:image_index(dataset/seq/c) for c in CAMERAS}
        by_pair={(r['frames']['front_l'],r['frames']['ouster2']):r for r in multi['matches']}
        if len(by_pair)!=len(multi['matches']):raise ValueError('Duplicate pair')
        audit.append({'sequence':seq,'period_ns':period,'file_counts':{c:len(indexes[c]) for c in CAMERAS},
            'slop_ns':multi['slop_ns'],'applied_offsets_ns':multi['applied_offsets_ns']})
        for event in (e for e in events if e['sequence']==seq):
            rows=[r for r in base['matches'] if int(event['trigger_sync_frame'])<=int(r['sync_frame'])<=int(event['end_sync_frame'])]
            if not rows or rows[0]['sync_frame']!=event['trigger_sync_frame'] or rows[-1]['sync_frame']!=event['end_sync_frame']:raise ValueError('Missing event endpoint')
            trigger=event['observation_trigger_timestamp_ns']
            if trigger!=rows[0]['sync_timestamp_ns']:raise ValueError('Event synchronized observation clock changed')
            primary_start=rows[0]['raw_timestamps_ns']['front_l']
            for window in windows(rows,primary_start,period):
                bindings=[bind_views(seq,row,multi,by_pair,indexes) for row in window.pop('rows')]
                for camera,evidence in (('front_left','E4_LEFT'),('front_right','E4_RIGHT')):
                    frames=[next(v for v in b['views'] if v['camera_id']==camera) for b in bindings]
                    for f in frames:
                        if f['source_status']=='AVAILABLE':remember(f['source_path']);f['source_sha256']=before[f['source_path']]['sha256']
                    available=not window['missing_slots'] and all(f['source_status']=='AVAILABLE' for f in frames)
                    status='READY' if available and len(frames)>=2 else 'TOO_SHORT_FOR_VIDEO' if available else 'MISSING_SYNC'
                    planned.append({'schema':'e4_continuous_refresh.v1','event_id':event['event_id'],'sequence':seq,'split':'train',
                        'variant':'ORIGINAL','evidence_id':evidence,'camera_id':camera,'version':window['version'],
                        'event_trigger_observation_timestamp_ns':trigger,'primary_first_raw_timestamp_ns':primary_start,
                        'availability':status,'frames':frames,**window})
        print(json.dumps({'audit_sequence':seq,'source_files_hashed':len(before),'segments_planned':len(planned)}),flush=True)
    output.mkdir(parents=True);write(output/'.incomplete',{'status':'MATERIALIZING'})
    write(output/'source_audit_before.json',before);write(output/'sequence_audit.json',audit)
    write_lines(output/'segment_plan.jsonl',planned)
    contract={'schema':'e4_continuous_refresh_contract.v1','segment_target_ms':1000,'kind':'VIDEO_UPDATE_NOT_ONE_FPS_STILL',
        'cameras':['front_left','front_right'],'codec':'INDEPENDENT_H264_MP4','codec_dependencies':[],
        'width':width,'crf':crf,'payload_padding':False,'frame_duplication':False,
        'clock':'NOMINAL_SOURCE_FRAME_SLOTS_WITH_RAW_TIMESTAMPS_PRESERVED',
        'ready_rule':'serial encoder per camera: max(window_end,latest_raw_capture,previous_encoder_finish)+measured_decode_resize_encode',
        'freshness_rule':'segment_window_end + configurable freshness_budget_ms (default 1000); not train verification deadline',
        'queue_rule':'E0 first, E1 fallback, E2/E3 above E4; newest ready segment replaces unsent older same-camera remainder',
        'receive_rule':'newer complete non-expired segment only; no rendering of stale or partial media',
        'ppo_scope':'E4 remains best-effort background outside existing PPO action map; no trained policy claim',
        'event_end_rule':'last partial segment not padded; fewer than two frames is TOO_SHORT_FOR_VIDEO',
        'source_scope':'ORIGINAL_ONLY_TRAIN; no synthetic clips materialized; no extra footage outside event',
        'operational_alarm_authorized':False}
    write(output/'e4_contract.json',contract)
    catalog=[];encoder_finish={}
    for i,row in enumerate(planned,1):
        r={**row,'payload':None,'ready_offset_from_event_ms':None,'generation_ms':None,'codec_dependencies':[]}
        r.pop('frames')
        if row['availability']=='READY':
            relative=f"segments/{row['event_id']}/{row['camera_id']}/segment_{row['version']:04d}.mp4"
            info=encode(row['frames'],output/relative,row['nominal_fps'],width,crf)
            latest=max(f['observation_timestamp_ns'] for f in row['frames'])
            key=(row['event_id'],row['camera_id'])
            capture_end=max(row['window_end_offset_ms'],(latest-row['event_trigger_observation_timestamp_ns'])/1e6)
            job_start=max(capture_end,encoder_finish.get(key,0.))
            ready=job_start+info['decode_resize_encode_ms'];encoder_finish[key]=ready
            r.update(payload={'path':relative,'bytes':info['bytes'],'sha256':info['sha256']},
                generation_ms=info['decode_resize_encode_ms'],encoder_wait_ms=job_start-capture_end,
                ready_offset_from_event_ms=ready,latest_observation_offset_ms=(latest-row['event_trigger_observation_timestamp_ns'])/1e6,
                observation_first_timestamp_ns=row['frames'][0]['observation_timestamp_ns'],
                observation_last_timestamp_ns=latest,encoding=info)
        catalog.append(r)
        if i%10==0 or i==len(planned):print(json.dumps({'segments_processed':i,'total':len(planned)}),flush=True)
    after={p:fingerprint(p) for p in before}
    if before!=after:raise ValueError('Source changed during materialization')
    write_lines(output/'evidence_catalog.jsonl',catalog)
    write(output/'source_integrity.json',{'after':after,'changed_files':[],'raw_lidar_payload_access':0,'val_test_payload_access':0})
    available=[r for r in catalog if r['payload']]
    sizes=[r['payload']['bytes'] for r in available]
    rates=[r['payload']['bytes']*8/r['encoding']['duration_ms']/1000 for r in available]
    timing=[r['generation_ms'] for r in available]
    summary={'events':len(events),'sequences':len(audit),'segments':len(catalog),'availability':dict(Counter(r['availability'] for r in catalog)),
        'payload_total_bytes':sum(sizes),'segment_bytes':{'min':min(sizes),'median':statistics.median(sizes),'max':max(sizes)},
        'segment_mbps':{'min':min(rates),'median':statistics.median(rates),'max':max(rates)},
        'processing_ms':{'min':min(timing),'median':statistics.median(timing),'p95':float(np.percentile(timing,95)),'max':max(timing)},
        'encoder_late_for_default_1s_freshness':sum(r['ready_offset_from_event_ms']>r['window_end_offset_ms']+1000 for r in available),
        'sources_unchanged':len(before),'ns3_executed':False,'gpu_used':False}
    write(output/'summary.json',summary)
    write_csv(output/'size_by_segment.csv',[{'event_id':r['event_id'],'camera_id':r['camera_id'],'version':r['version'],
        'availability':r['availability'],'bytes':r['payload']['bytes'] if r['payload'] else None,
        'duration_ms':r.get('encoding',{}).get('duration_ms'),'generation_ms':r['generation_ms'],
        'ready_offset_ms':r['ready_offset_from_event_ms'],'partial_tail':r['partial_tail']} for r in catalog])
    cards=[]
    for event in events:
        entries=[r for r in catalog if r['event_id']==event['event_id']]
        blocks=[]
        for r in entries:
            src=html.escape(r['payload']['path']) if r['payload'] else ''
            media=f'<video controls preload="none" width="480" src="{src}"></video>' if src else html.escape(r['availability'])
            blocks.append(f'<article><b>{r["camera_id"]} · v{r["version"]} · {r["window_start_offset_ms"]/1000:g}–{r["window_end_offset_ms"]/1000:g}s</b><br>{media}</article>')
        cards.append(f'<details><summary>{html.escape(event["event_id"])}</summary><div class="grid">'+''.join(blocks)+'</div></details>')
    page='<meta charset="utf-8"><title>E4 1초 영상 갱신</title><style>body{background:#14202e;color:white;font:16px sans-serif;padding:24px}.grid{display:flex;flex-wrap:wrap;gap:12px}video{max-width:100%}details{margin:18px 0}article{max-width:100%}</style><h1>E4: 1초 단위 다중 카메라 영상 갱신</h1><p>실제 train 프레임. 영상별 독립 재생. 마지막 짧은 조각은 반복하지 않습니다. ns-3 수신 결과가 아닌 원본 전송 후보입니다.</p>'+''.join(cards)
    with (output/'index.html').open('x',encoding='utf-8') as f:f.write(page)
    (output/'.incomplete').unlink();print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--width',type=int,default=1280);p.add_argument('--crf',type=int,default=20)
    a=p.parse_args()
    if a.width<160 or a.width>1920 or not 0<=a.crf<=51:p.error('Invalid encoding profile')
    build(a.output,a.width,a.crf)
