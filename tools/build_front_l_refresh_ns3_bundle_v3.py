#!/usr/bin/env python3
"""Package new continuous E4 videos with unchanged E0--E3 for local DL experiments."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import platform
import tarfile
from run_multicamera_ns3_v1 import read,lines,digest,write,write_lines,inside
from run_front_l_refresh_ns3_v3 import verify

ROOT=Path(__file__).resolve().parents[1]

def publish_review(output,groups,catalog):
    import html
    cards=[]
    for group in groups:
        rows=[r for r in catalog if r['group_id']==group['group_id']]
        e2=next(r for r in rows if r['evidence_id']=='E2')
        e3=next(r for r in rows if r['evidence_id']=='E3')
        def video(row):
            if row['payload'] is None:return '<p>'+html.escape(row['availability'])+'</p>'
            return '<video controls preload="none" width="480" src="'+html.escape(row['payload']['path'])+'"></video>'
        parts=['<figure><img width="480" src="'+html.escape(e2['payload']['path'])+'"><figcaption>E2 · front_l 원본 사진</figcaption></figure>',
               '<figure>'+video(e3)+'<figcaption>E3 · front_l 독립 클립</figcaption></figure>']
        for row in rows:
            if row['evidence_id']=='E4':
                parts.append('<figure>'+video(row)+'<figcaption>E4 · front_l v'+str(row['version'])+' · '+str(row['window_start_offset_ms']/1000)+'–'+str(row['window_end_offset_ms']/1000)+'s</figcaption></figure>')
        cards.append('<details><summary>'+html.escape(group['event_id'])+'</summary><div class="grid">'+''.join(parts)+'</div></details>')
    page='<meta charset="utf-8"><title>front_l E2·E3·E4</title><style>body{background:#14202e;color:white;font:16px sans-serif;padding:24px}.grid{display:flex;flex-wrap:wrap;gap:12px}img,video{max-width:100%}figure{margin:0}details{margin:18px 0}</style><h1>롱레인지 front_l 한 대: E2 사진 / E3 클립 / E4 1초 갱신</h1><p>같은 ORIGINAL 조건. E4 기본 허용 지연 2초, 비교 0.5/1/2초. E2/E3는 기존 파일 유지. 원본 조건은 완벽한 맑음 판정이 아닙니다. ns-3 수신 결과가 아닌 전송 후보입니다.</p>'+''.join(cards)
    with (output/'index.html').open('x',encoding='utf-8') as f:f.write(page)

def build(output,archive=False):
    output=output.resolve()
    if output.exists():raise FileExistsError(output)
    old=ROOT/'outputs/communication/ns3_e4_video_refresh_bundle_v2'
    videos=ROOT/'outputs/communication/train_front_l_e4_refresh_v1'
    benchmark_path=ROOT/'outputs/communication/front_l_e4_encoder_benchmark_v1/benchmark.json'
    benchmark=read(benchmark_path)
    if (videos/'.incomplete').exists():raise ValueError('Video materialization incomplete')
    groups=[g for g in lines(old/'event_groups.jsonl') if g['variant']=='ORIGINAL']
    if len(groups)!=30 or any(g['split']!='train' for g in groups):raise ValueError('30 original train events required')
    initial=lines(old/'evidence_catalog.jsonl');segments=lines(videos/'evidence_catalog.jsonl')
    before={}
    def remember(path):
        path=Path(path).resolve(strict=True);s=path.stat()
        if str(path) not in before:before[str(path)]={'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'sha256':digest(path)}
        return path
    for p in (old/'event_groups.jsonl',old/'evidence_catalog.jsonl',old/'experiment_matrix.jsonl',
              videos/'evidence_catalog.jsonl',videos/'e4_contract.json',videos/'summary.json',videos/'source_integrity.json',benchmark_path,Path(__file__)):
        remember(p)
    for receipt in benchmark['receipts']:
        segment=next(r for r in segments if r['event_id']==receipt['event_id'] and r['camera_id']==receipt['camera_id'] and r['version']==receipt['version'])
        if segment['payload']['sha256']!=receipt['payload_sha256'] or segment['payload']['bytes']!=receipt['payload_bytes']:raise ValueError('Benchmark output is not identical to dataset video')
    output.mkdir(parents=True);write(output/'.incomplete',{'status':'BUILDING'})
    copied={}
    def copy(path,relative=None,expected=None):
        path=remember(path);fp=before[str(path)]
        if expected and (expected['bytes']!=fp['bytes'] or expected['sha256']!=fp['sha256']):raise ValueError('Source payload mismatch')
        rel=relative or f"payloads/by_sha256/{fp['sha256']}{''.join(path.suffixes)}";dst=output/rel
        if rel not in copied:
            dst.parent.mkdir(parents=True,exist_ok=True)
            with path.open('rb') as inp,dst.open('xb') as out:shutil.copyfileobj(inp,out)
            copied[rel]=fp['sha256']
        elif copied[rel]!=fp['sha256']:raise ValueError('Conflicting target')
        return {'path':rel,'bytes':fp['bytes'],'sha256':fp['sha256']}
    catalog=[];encoder_finish={}
    import gzip
    for group in groups:
        group['legacy_multicamera_refresh_count']=group.get('camera_refresh_count')
        group.update(e4_representation='FRONT_L_CONTINUOUS_ONE_SECOND_VIDEO_REFRESH',variant='ORIGINAL',camera_id='front_l',camera_condition_id='front_l/ORIGINAL',
            e4_update_count_per_camera=max(r['version'] for r in segments if r['event_id']==group['event_id']))
        group['camera_refresh_count']=group['e4_update_count_per_camera']
        for row in initial:
            if row['group_id']!=group['group_id'] or row['evidence_id'].startswith('E4'):continue
            row={**row,'schema':'front_l_refresh_transport_evidence.v3'}
            row['payload']=copy(inside(old,row['payload']['path']),expected=row['payload'])
            if row['variant']!='ORIGINAL':raise ValueError('Do not substitute original for degraded media')
            if row['evidence_id']=='E2' and row.get('camera_id')!='front_l':raise ValueError('Frozen E2 is not front_l')
            if row['evidence_id']=='E3':
                receipt_path=ROOT/f"outputs/communication/train_multi_event_communication_dataset_v2/payloads/{row['event_id']}/E3/receipt.json"
                remember(receipt_path);receipt=read(receipt_path)
                if receipt['sha256']!=row['payload']['sha256']:raise ValueError('Frozen E3 source changed')
            if row['evidence_id'] in ('E2','E3'):row.update(camera_id='front_l',camera_condition_id='front_l/ORIGINAL')
            if row['evidence_id']=='E0':
                data=json.loads(gzip.decompress(inside(old,row['payload']['path']).read_bytes()))
                copy(inside(old,data['detail_ref']),relative=data['detail_ref'])
            catalog.append(row)
        for segment in (r for r in segments if r['event_id']==group['event_id']):
            row={**segment,'schema':'front_l_refresh_transport_evidence.v3','group_id':group['group_id'],
                'message_id':f"{group['group_id']}-{segment['evidence_id']}-refresh{segment['version']:04d}",
                'trigger_sim_time_ms':None,'ready_sim_time_ms':None,'freshness_expiry_sim_time_ms':None,
                'verification_deadline_sim_time_ms':None,'selection_role':'BEST_EFFORT_REFRESH_OUTSIDE_EXISTING_PPO',
                'effective_deadline_type':'PER_SEGMENT_FRESHNESS_NOT_KINEMATIC_VERIFICATION'}
            if row['payload']:row['payload']=copy(inside(videos,row['payload']['path']),expected=row['payload'])
            if row['availability']=='READY':
                models={'OFFLINE_REPLAY_TOTAL':row['ready_offset_from_event_ms']}
                for mode,latency in (('RGB_BUFFER_PROFILE_MEDIAN',benchmark['profile_median_ms']),('RGB_BUFFER_PROFILE_P95',benchmark['profile_p95_ms'])):
                    key=(row['event_id'],row['camera_id'],mode)
                    capture_end=max(row['window_end_offset_ms'],row['latest_observation_offset_ms'])
                    finish=max(capture_end,encoder_finish.get(key,0.))+latency
                    encoder_finish[key]=finish;models[mode]=finish
                row.update(ready_models_offset_ms=models,ready_offset_from_event_ms=models['RGB_BUFFER_PROFILE_MEDIAN'],
                    readiness_status='MEASURED_TRAIN_PROFILE_SCENARIO_ASSUMPTION_NOT_PER_SEGMENT_RUNTIME_GUARANTEE')
            catalog.append(row)
    cases=[]
    for prior in lines(old/'experiment_matrix.jsonl'):
        if prior['e4_mode'] not in ('NO_E4','LEFT'):continue
        mode='FRONT_L' if prior['e4_mode']=='LEFT' else 'NO_E4'
        case={**prior,'case_id':'front-l-'+prior['case_id'].replace('-left-','-front_l-'),'e4_mode':mode}
        cases.append(case)
    write_lines(output/'event_groups.jsonl',groups);write_lines(output/'evidence_catalog.jsonl',catalog);write_lines(output/'experiment_matrix.jsonl',cases)
    for relative,source in [
        ('run_front_l_refresh_ns3_v3.py',ROOT/'tools/run_front_l_refresh_ns3_v3.py'),('run_multicamera_ns3_v1.py',ROOT/'tools/run_multicamera_ns3_v1.py'),
        ('ns3/lte_railway_front_l_refresh_v3.cc',ROOT/'ns3_integration/lte_railway_front_l_refresh_v3.cc'),('ns3/front_l_refresh_core_v3.h',ROOT/'ns3_integration/front_l_refresh_core_v3.h'),
        ('README.md',ROOT/'ns3_integration/FRONT_L_E4_REFRESH_V3_README.md'),('e4_contract.json',videos/'e4_contract.json'),
        ('video_generation_summary.json',videos/'summary.json'),('encoder_benchmark.json',benchmark_path)]:copy(source,relative=relative)
    write(output/'readiness_contract.json',{'default':'RGB_BUFFER_PROFILE_MEDIAN','alternatives':['RGB_BUFFER_PROFILE_P95','OFFLINE_REPLAY_TOTAL'],
        'rgb_profile_assumption':'already-acquired RGB in memory; measured resize/encoder startup/encoding; no PNG disk IO',
        'profile_median_ms':benchmark['profile_median_ms'],'profile_p95_ms':benchmark['profile_p95_ms'],
        'not_guaranteed':'1-second cadence cannot be guaranteed when serial encoder service time exceeds 1 second',
        'queue':'one front_l encoder; ready=max(capture_end,previous_finish)+service_time; short tails use same conservative profile cost',
        'offline_model':'actual disk PNG decode+resize+encoding single-pass replay time retained separately'})
    write(output/'refresh_transport_contract.json',{'update_period_ms':1000,'default_freshness_budget_ms':2000,
        'freshness_budget_sensitivity_ms':[500,1000,2000],'default_pacing_ms':0.2,'pacing_sensitivity_ms':[0.2,1,5],
        'definition':'freshness expiry = segment window end + budget; update cadence is independent of delivery latency',
        'camera_id':'front_l','condition_rule':'E2/E3/E4 must share front_l/ORIGINAL; degraded variants not materialized'})
    write(output/'encoder_environment.json',{'ffmpeg_version':subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],
        'ffprobe_version':subprocess.check_output(['ffprobe','-version'],text=True).splitlines()[0],
        'python_version':platform.python_version(),'platform':platform.platform(),
        'cpu_measurement_note':'shared server load during measurement; not isolated real-time hardware benchmark'})
    write(output/'model_registry.json',{'schema':'front_l_refresh_models.v3','lightgbm':'NOT_ATTACHED','ppo':'NOT_ATTACHED',
        'old_model_action_mapping_reused':False,'fixed':['E0 mandatory','E1 fallback'],'PPO_target_remains':['E2','E3'],
        'E4':'best-effort 1s refresh controller outside existing PPO; baseline NO_E4/FRONT_L',
        'research_question':'Does continuous E4 competition affect urgent evidence deadlines and information freshness?',
        'not_claimed':'Large bytes alone do not demonstrate PPO advantage'})
    write(output/'metrics_contract.json',{'schema':'front_l_refresh_metrics.v1',
        'E0_E3':'verification deadline from train kinematics; E0/E1 transmit even if expired',
        'E4':'per-segment window end + freshness budget, may continue beyond event verification deadline',
        'aoi_ms':'sim_now - last DISPLAYED segment last raw camera observation mapped to simulation time',
        'update_gap_ms':'sim_now - latest DISPLAYED segment reception; null before first display',
        'refresh_gap_fraction':'fraction of telemetry samples in monitoring window with no first display or update_gap > 1000ms',
        'monitoring_window':'first segment window end through last segment window end + freshness budget',
        'stale_handling':'drop unsent obsolete remainder; ignore expired/out-of-order complete segments; in-flight packets cannot be recalled',
        'display_proxy':'network complete, not measured decode/playback; stalls are refresh-gap proxies, not player-buffer stall',
        'quality_oracle_used':False,'bytes_inflated':False})
    publish_review(output,groups,catalog)
    after={p:{'bytes':Path(p).stat().st_size,'mtime_ns':Path(p).stat().st_mtime_ns,'sha256':digest(p)} for p in before}
    if after!=before:raise ValueError('Source changed during bundle build')
    write(output/'source_integrity.json',{'before':before,'after':after,'changed_files':[],'raw_payload_reads_during_packaging':0})
    write(output/'build_summary.json',{'events':len(groups),'catalog_rows':len(catalog),'e4_segments':len(segments),
        'cases_by_stage':dict(Counter(c['stage'] for c in cases)),'sources_unchanged':len(before),
        'availability':dict(Counter(r['availability'] for r in catalog)),'ns3_compile_run':'NOT_EXECUTED_NS3_NOT_INSTALLED_ON_SERVER',
        'PPO_training_or_evaluation':'NOT_EXECUTED'})
    files={p.relative_to(output).as_posix():{'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(output.rglob('*')) if p.is_file() and p.name!='.incomplete'}
    write(output/'bundle_manifest.json',{'schema':'front_l_refresh_ns3_bundle.v3','files':files,'wireless_direction':'DOWNLINK','time_basis':'ABSOLUTE_NS3_SIMULATION_MS',
        'baseline_only':True,'source_split':'train','previous_bundle_modified':False})
    write(output/'validation_report.json',verify(output,allow_incomplete=True));(output/'.incomplete').unlink()
    if archive:
        target=output.with_suffix('.tar.gz')
        with target.open('xb') as out:
            with tarfile.open(fileobj=out,mode='w:gz') as tar:tar.add(output,arcname=output.name)
        print({'archive':str(target),'bytes':target.stat().st_size,'sha256':digest(target)})
    print(read(output/'build_summary.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--archive',action='store_true')
    a=p.parse_args();build(a.output,a.archive)

