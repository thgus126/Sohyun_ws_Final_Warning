#!/usr/bin/env python3
"""Audit and materialize train-only front_l E4 updates without touching sources."""
from __future__ import annotations
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import statistics
import numpy as np
import yaml
from PIL import Image
from build_e4_refresh_video_dataset_v1 import windows, encode
from build_multicamera_e4_pilot import image_index, fingerprint
from run_multicamera_ns3_v1 import read, lines, write, write_lines, write_csv

ROOT=Path(__file__).resolve().parents[1]

def bind_primary(row,index):
    fid=row['frames']['front_l']
    if fid not in index:raise ValueError('Missing canonical front_l frame')
    path,stamp=index[fid]
    if stamp!=row['raw_timestamps_ns']['front_l']:raise ValueError('Filename/metadata timestamp mismatch')
    return {'camera_id':'front_l','source_status':'AVAILABLE','source_path':str(path),
        'source_frame':fid,'observation_timestamp_ns':stamp,'sync_frame':row['sync_frame'],
        'os2_source_frame_ref':row['frames']['ouster2']}

def build(output,width=1280,crf=20):
    output=output.resolve()
    if output.exists():raise FileExistsError(output)
    config_path=ROOT/'configs/project_t7_successor.yaml';config=yaml.safe_load(config_path.read_text())
    dataset=Path(config['paths']['dataset_root']).resolve(strict=True)
    if dataset==output or dataset in output.parents or output in dataset.parents:raise ValueError('Output overlaps source')
    event_path=ROOT/'outputs/communication/train_multi_event_communication_dataset_v2/events.jsonl'
    events=lines(event_path)
    if len(events)!=30 or len({e['event_id'] for e in events})!=30 or any(e['split']!='train' for e in events):raise ValueError('Expected 30 frozen train events')
    before={};planned=[];audit=[]
    def remember(path):
        path=Path(path).resolve(strict=True)
        if str(path) not in before:before[str(path)]=fingerprint(path)
    for path in (config_path,event_path,Path(__file__),ROOT/'tools/build_e4_refresh_video_dataset_v1.py',ROOT/'tools/build_multicamera_e4_pilot.py'):
        remember(path)
    for seq in sorted({e['sequence'] for e in events}):
        if seq not in config['split']['train_sequences']:raise PermissionError('Only train sequences allowed')
        metadata_path=dataset/seq/'_time_sync_front_l_v1/sync_metadata.json';remember(metadata_path)
        meta=read(metadata_path)
        if meta['status']!='success' or meta['sequence']!=seq:raise ValueError('Invalid canonical sync metadata')
        index=image_index(dataset/seq/'front_l')
        stamps=[r['raw_timestamps_ns']['front_l'] for r in meta['matches']]
        if any(b<=a for a,b in zip(stamps,stamps[1:])):raise ValueError('Reversed source timestamps')
        period=statistics.median(b-a for a,b in zip(stamps,stamps[1:]))
        selected_count=0
        for event in (e for e in events if e['sequence']==seq):
            rows=[r for r in meta['matches'] if int(event['trigger_sync_frame'])<=int(r['sync_frame'])<=int(event['end_sync_frame'])]
            if not rows or rows[0]['sync_frame']!=event['trigger_sync_frame'] or rows[-1]['sync_frame']!=event['end_sync_frame']:raise ValueError('Event endpoint missing')
            trigger=event['observation_trigger_timestamp_ns']
            if trigger!=rows[0]['sync_timestamp_ns']:raise ValueError('Synchronized event clock changed')
            primary_start=rows[0]['raw_timestamps_ns']['front_l']
            for window in windows(rows,primary_start,period):
                frames=[bind_primary(r,index) for r in window.pop('rows')]
                for frame in frames:
                    remember(frame['source_path']);frame['source_sha256']=before[frame['source_path']]['sha256']
                    with Image.open(frame['source_path']) as image:
                        if image.format!='PNG' or image.size!=(1920,1536):raise ValueError('Unexpected front_l source format/dimensions')
                available=not window['missing_slots']
                status='READY' if available and len(frames)>=2 else 'TOO_SHORT_FOR_VIDEO' if available else 'MISSING_SYNC'
                planned.append({'schema':'front_l_continuous_refresh.v1','event_id':event['event_id'],'sequence':seq,'split':'train',
                    'variant':'ORIGINAL','camera_condition_id':'front_l/ORIGINAL','evidence_id':'E4','camera_id':'front_l',
                    'version':window['version'],'event_trigger_observation_timestamp_ns':trigger,
                    'primary_first_raw_timestamp_ns':primary_start,'availability':status,'frames':frames,**window})
                selected_count+=len(frames)
        audit.append({'sequence':seq,'front_l_file_count':len(index),'selected_frame_references':selected_count,
            'source_format':'PNG','source_size':[1920,1536],'period_ns':period,'metadata_path':str(metadata_path)})
        print(json.dumps({'audit_sequence':seq,'sources_hashed':len(before),'segments_planned':len(planned)}),flush=True)
    output.mkdir(parents=True);write(output/'.incomplete',{'status':'MATERIALIZING'})
    write(output/'source_audit_before.json',before);write(output/'sequence_audit.json',audit);write_lines(output/'segment_plan.jsonl',planned)
    write(output/'e4_contract.json',{'schema':'front_l_continuous_refresh_contract.v1','camera_id':'front_l','evidence_id':'E4',
        'segment_target_ms':1000,'default_freshness_budget_ms':2000,'freshness_sensitivity_ms':[500,1000,2000],
        'freshness_rule':'segment window end + budget; not initial train verification deadline',
        'kind':'VIDEO_UPDATE_NOT_ONE_FPS_STILL','codec':'INDEPENDENT_H264_MP4','width':width,'crf':crf,
        'codec_dependencies':[],'payload_padding':False,'frame_duplication':False,
        'condition':'ORIGINAL only; no unverified claim that original footage is perfectly clean',
        'condition_rule':'E2/E3/E4 must share front_l and the same condition_id; mixed conditions rejected',
        'degraded_variant_status':'NOT_MATERIALIZED; never substitute original footage for degraded E4',
        'other_camera_payload_access':0,'raw_lidar_payload_access':0,'val_test_payload_access':0,
        'ppo_scope':'best-effort E4 outside existing PPO; NO_E4 / FRONT_L fixed baselines',
        'operational_alarm_authorized':False})
    catalog=[];finish={}
    for number,row in enumerate(planned,1):
        r={k:v for k,v in row.items() if k!='frames'}
        r.update(payload=None,ready_offset_from_event_ms=None,generation_ms=None,codec_dependencies=[])
        if row['availability']=='READY':
            relative=f"segments/{row['event_id']}/front_l/segment_{row['version']:04d}.mp4"
            info=encode(row['frames'],output/relative,row['nominal_fps'],width,crf)
            latest=max(f['observation_timestamp_ns'] for f in row['frames'])
            observed=(latest-row['event_trigger_observation_timestamp_ns'])/1e6
            capture_end=max(row['window_end_offset_ms'],observed)
            start=max(capture_end,finish.get(row['event_id'],0.));ready=start+info['decode_resize_encode_ms'];finish[row['event_id']]=ready
            r.update(payload={'path':relative,'bytes':info['bytes'],'sha256':info['sha256']},encoding=info,
                generation_ms=info['decode_resize_encode_ms'],encoder_wait_ms=start-capture_end,ready_offset_from_event_ms=ready,
                latest_observation_offset_ms=observed,observation_first_timestamp_ns=row['frames'][0]['observation_timestamp_ns'],
                observation_last_timestamp_ns=latest)
        catalog.append(r)
        if number%10==0 or number==len(planned):print(json.dumps({'segments_processed':number,'total':len(planned)}),flush=True)
    after={p:fingerprint(p) for p in before}
    if before!=after:raise ValueError('Input changed during generation')
    write_lines(output/'evidence_catalog.jsonl',catalog)
    write(output/'source_integrity.json',{'after':after,'changed_files':[],'other_camera_payload_access':0,'raw_lidar_payload_access':0,'val_test_payload_access':0})
    ready=[r for r in catalog if r['payload']];full=[r for r in ready if not r['partial_tail']]
    def stats(values):return {'min':min(values),'median':statistics.median(values),'p95':float(np.percentile(values,95)),'max':max(values)}
    summary={'events':len(events),'sequences':len(audit),'camera_id':'front_l','segments':len(catalog),
        'availability':dict(Counter(r['availability'] for r in catalog)),'payload_total_bytes':sum(r['payload']['bytes'] for r in ready),
        'segment_bytes':stats([r['payload']['bytes'] for r in ready]),'full_second_bytes':stats([r['payload']['bytes'] for r in full]),
        'processing_ms':stats([r['generation_ms'] for r in ready]),'sources_unchanged':len(before),'ns3_executed':False,'gpu_used':False}
    write(output/'summary.json',summary)
    write_csv(output/'size_by_segment.csv',[{'event_id':r['event_id'],'version':r['version'],'camera_id':'front_l','availability':r['availability'],
        'bytes':r['payload']['bytes'] if r['payload'] else None,'duration_ms':r.get('encoding',{}).get('duration_ms'),
        'generation_ms':r['generation_ms'],'partial_tail':r['partial_tail']} for r in catalog])
    cards=[]
    for event in events:
        blocks=[]
        for r in (r for r in catalog if r['event_id']==event['event_id']):
            content=f'<video controls preload="none" width="480" src="{html.escape(r["payload"]["path"])}"></video>' if r['payload'] else r['availability']
            blocks.append(f'<article><b>front_l · E4 v{r["version"]} · {r["window_start_offset_ms"]/1000:g}–{r["window_end_offset_ms"]/1000:g}s</b><br>{content}</article>')
        cards.append(f'<details><summary>{html.escape(event["event_id"])}</summary><div class="grid">'+''.join(blocks)+'</div></details>')
    page='<meta charset="utf-8"><title>front_l E4 영상 갱신</title><style>body{background:#14202e;color:white;font:16px sans-serif;padding:24px}.grid{display:flex;flex-wrap:wrap;gap:12px}video{max-width:100%}details{margin:18px 0}</style><h1>E4: 롱레인지 front_l 한 대 · 1초 영상 갱신</h1><p>원본 조건 train 30사건. 기본 허용 지연은 구간 종료 후 2초. 0.5/1/2초 비교. 짧거나 누락된 구간을 복제하지 않습니다. 전송 후보이며 ns-3 수신 결과가 아닙니다.</p>'+''.join(cards)
    with (output/'index.html').open('x',encoding='utf-8') as f:f.write(page)
    (output/'.incomplete').unlink();print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--width',type=int,default=1280);p.add_argument('--crf',type=int,default=20);a=p.parse_args()
    if not 160<=a.width<=1920 or not 0<=a.crf<=51:p.error('Invalid codec profile')
    build(a.output,a.width,a.crf)
