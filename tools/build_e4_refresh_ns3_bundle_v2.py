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
from run_refresh_ns3_v2 import verify

ROOT=Path(__file__).resolve().parents[1]

def build(output,archive=False):
    output=output.resolve()
    if output.exists():raise FileExistsError(output)
    old=ROOT/'outputs/communication/ns3_multicamera_e4_bundle_v1'
    videos=ROOT/'outputs/communication/train_e4_video_refresh_v1'
    benchmark_path=ROOT/'outputs/communication/e4_video_encoder_benchmark_v1/benchmark.json'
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
        group['legacy_still_camera_refresh_count']=group.get('camera_refresh_count')
        group.update(e4_representation='CONTINUOUS_ONE_SECOND_VIDEO_REFRESH',variant='ORIGINAL',
            e4_update_count_per_camera=max(r['version'] for r in segments if r['event_id']==group['event_id']))
        group['camera_refresh_count']=group['e4_update_count_per_camera']
        for row in initial:
            if row['group_id']!=group['group_id'] or row['evidence_id'].startswith('E4'):continue
            row={**row,'schema':'continuous_refresh_transport_evidence.v2'}
            row['payload']=copy(inside(old,row['payload']['path']),expected=row['payload'])
            if row['evidence_id']=='E0':
                data=json.loads(gzip.decompress(inside(old,row['payload']['path']).read_bytes()))
                copy(inside(old,data['detail_ref']),relative=data['detail_ref'])
            catalog.append(row)
        for segment in (r for r in segments if r['event_id']==group['event_id']):
            row={**segment,'schema':'continuous_refresh_transport_evidence.v2','group_id':group['group_id'],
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
    cases=[];oldcases=lines(old/'experiment_matrix.jsonl')
    for case in oldcases:
        if case['variant']!='ORIGINAL' or case['stage'] not in ('smoke','baseline_original','load_pacing'):continue
        cases.append({**case,'case_id':'refresh-'+case['case_id'],'freshness_budget_ms':2000.,'e4_ready_model':'RGB_BUFFER_PROFILE_MEDIAN'})
        if case['stage']=='load_pacing' and case['pacing_ms']==1:
            cases.append({**cases[-1],'case_id':cases[-1]['case_id'].replace('-p1-','-p0.2-'),'pacing_ms':0.2})
        elif case['stage'] in ('smoke','baseline_original'):
            cases[-1]['pacing_ms']=0.2;cases[-1]['case_id']=cases[-1]['case_id'].replace('-p1-','-p0.2-')
    pilot_ids={c['group_id'] for c in cases if c['stage']=='load_pacing'}
    for group in groups:
        if group['group_id'] not in pilot_ids:continue
        base=next(c for c in cases if c['group_id']==group['group_id'])
        for mode in ('LEFT','RIGHT','BOTH'):
            for seed in (1,2,3):
                for budget in (500.,1000.,2000.):
                    cases.append({**base,'case_id':f"freshness-{group['group_id']}-{mode.lower()}-s{seed}-f{int(budget)}",'stage':'freshness_sensitivity',
                        'e4_mode':mode,'rng_run':seed,'background_mbps':20,'pacing_ms':0.2,'freshness_budget_ms':budget})
        for mode in ('NO_E4','LEFT','RIGHT','BOTH'):
            for seed in (1,2,3):
                for model in ('RGB_BUFFER_PROFILE_MEDIAN','RGB_BUFFER_PROFILE_P95','OFFLINE_REPLAY_TOTAL'):
                    cases.append({**base,'case_id':f"readiness-{group['group_id']}-{mode.lower()}-s{seed}-{model.lower()}",
                        'stage':'readiness_sensitivity','e4_mode':mode,'rng_run':seed,'e4_ready_model':model,
                        'background_mbps':20,'pacing_ms':0.2,'freshness_budget_ms':2000.})
    write_lines(output/'event_groups.jsonl',groups);write_lines(output/'evidence_catalog.jsonl',catalog);write_lines(output/'experiment_matrix.jsonl',cases)
    for relative,source in [
        ('run_refresh_ns3_v2.py',ROOT/'tools/run_refresh_ns3_v2.py'),('run_multicamera_ns3_v1.py',ROOT/'tools/run_multicamera_ns3_v1.py'),
        ('ns3/lte_railway_refresh_v2.cc',ROOT/'ns3_integration/lte_railway_refresh_v2.cc'),('ns3/e4_refresh_core_v2.h',ROOT/'ns3_integration/e4_refresh_core_v2.h'),
        ('README.md',ROOT/'ns3_integration/E4_REFRESH_NS3_V2_README.md'),('e4_contract.json',videos/'e4_contract.json'),
        ('video_generation_summary.json',videos/'summary.json'),('encoder_benchmark.json',benchmark_path)]:copy(source,relative=relative)
    write(output/'readiness_contract.json',{'default':'RGB_BUFFER_PROFILE_MEDIAN','alternatives':['RGB_BUFFER_PROFILE_P95','OFFLINE_REPLAY_TOTAL'],
        'rgb_profile_assumption':'already-acquired RGB in memory; measured resize/encoder startup/encoding; no PNG disk IO',
        'profile_median_ms':benchmark['profile_median_ms'],'profile_p95_ms':benchmark['profile_p95_ms'],
        'not_guaranteed':'1-second cadence cannot be guaranteed when serial encoder service time exceeds 1 second',
        'queue':'one independent encoder per camera; ready=max(capture_end,previous_finish)+service_time; short tails use same conservative profile cost',
        'offline_model':'actual disk PNG decode+resize+encoding single-pass replay time retained separately'})
    write(output/'refresh_transport_contract.json',{'update_period_ms':1000,'default_freshness_budget_ms':2000,
        'freshness_budget_sensitivity_ms':[500,1000,2000],'default_pacing_ms':0.2,'pacing_sensitivity_ms':[0.2,1,5],
        'definition':'freshness expiry = segment window end + budget; update cadence is independent of delivery latency',
        'raw_generator_contract':'e4_contract.json describes materializer diagnostics with a 1000ms lateness check, not the selected transport budget'})
    write(output/'encoder_environment.json',{'ffmpeg_version':subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],
        'ffprobe_version':subprocess.check_output(['ffprobe','-version'],text=True).splitlines()[0],
        'python_version':platform.python_version(),'platform':platform.platform(),
        'cpu_measurement_note':'shared server load during measurement; not isolated real-time hardware benchmark'})
    write(output/'model_registry.json',{'schema':'continuous_refresh_models.v2','lightgbm':'NOT_ATTACHED','ppo':'NOT_ATTACHED',
        'old_model_action_mapping_reused':False,'fixed':['E0 mandatory','E1 fallback'],'PPO_target_remains':['E2','E3'],
        'E4':'best-effort 1s refresh controller outside existing PPO; baseline NO_E4/LEFT/RIGHT/BOTH',
        'research_question':'Does continuous E4 competition affect urgent evidence deadlines and information freshness?',
        'not_claimed':'Large bytes alone do not demonstrate PPO advantage'})
    write(output/'metrics_contract.json',{'schema':'e4_refresh_metrics.v1',
        'E0_E3':'verification deadline from train kinematics; E0/E1 transmit even if expired',
        'E4':'per-segment window end + freshness budget, may continue beyond event verification deadline',
        'aoi_ms':'sim_now - last DISPLAYED segment last raw camera observation mapped to simulation time',
        'update_gap_ms':'sim_now - latest DISPLAYED segment reception; null before first display',
        'refresh_gap_fraction':'fraction of telemetry samples in monitoring window with no first display or update_gap > 1000ms',
        'monitoring_window':'first segment window end through last segment window end + freshness budget',
        'stale_handling':'drop unsent obsolete remainder; ignore expired/out-of-order complete segments; in-flight packets cannot be recalled',
        'display_proxy':'network complete, not measured decode/playback; stalls are refresh-gap proxies, not player-buffer stall',
        'quality_oracle_used':False,'bytes_inflated':False})
    after={p:{'bytes':Path(p).stat().st_size,'mtime_ns':Path(p).stat().st_mtime_ns,'sha256':digest(p)} for p in before}
    if after!=before:raise ValueError('Source changed during bundle build')
    write(output/'source_integrity.json',{'before':before,'after':after,'changed_files':[],'raw_payload_reads_during_packaging':0})
    write(output/'build_summary.json',{'events':len(groups),'catalog_rows':len(catalog),'e4_segments':len(segments),
        'cases_by_stage':dict(Counter(c['stage'] for c in cases)),'sources_unchanged':len(before),
        'availability':dict(Counter(r['availability'] for r in catalog)),'ns3_compile_run':'NOT_EXECUTED_NS3_NOT_INSTALLED_ON_SERVER',
        'PPO_training_or_evaluation':'NOT_EXECUTED'})
    files={p.relative_to(output).as_posix():{'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(output.rglob('*')) if p.is_file() and p.name!='.incomplete'}
    write(output/'bundle_manifest.json',{'schema':'e4_refresh_ns3_bundle.v2','files':files,'wireless_direction':'DOWNLINK','time_basis':'ABSOLUTE_NS3_SIMULATION_MS',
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
