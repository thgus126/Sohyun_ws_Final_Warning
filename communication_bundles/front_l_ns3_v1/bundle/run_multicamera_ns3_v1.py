#!/usr/bin/env python3
"""Portable Python-stdlib runner/validator/analyzer for the multicamera DL bundle."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

MODES=('NO_E4','LEFT','RIGHT','BOTH')
SCHEDULE_FIELDS=('message_id','evidence_id','version','ready_sim_time_ms','payload_bytes','mandatory','priority','availability','payload_sha256')
RESULT_FIELDS=('message_id','evidence_id','version','availability','selected','ready_sim_time_ms','verification_deadline_sim_time_ms','first_tx_sim_time_ms','last_tx_sim_time_ms','complete_rx_sim_time_ms','payload_bytes','tx_payload_bytes','rx_payload_bytes','packets_tx','packets_rx','app_header_tx_bytes','status','deadline_met')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def lines(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s]
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(1024*1024):h.update(chunk)
    return h.hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def write_lines(path,rows):
    with Path(path).open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
def write_csv(path,rows,fields=None):
    with Path(path).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def csv_rows(path):
    with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def inside(root,relative):
    p=(root/relative).resolve(strict=True)
    if root.resolve() not in p.parents:raise ValueError(f'Escaping bundle path: {relative}')
    return p
def selected(evidence,mode):
    if mode not in MODES:raise ValueError('Unknown mode')
    return evidence not in ('E4_LEFT','E4_RIGHT') or (evidence=='E4_LEFT' and mode in ('LEFT','BOTH')) or (evidence=='E4_RIGHT' and mode in ('RIGHT','BOTH'))
def finite(value):
    x=float(value)
    if not math.isfinite(x):raise ValueError('Nonfinite result')
    return x
def verify(bundle,allow_incomplete=False):
    if (bundle/'.incomplete').exists() and not allow_incomplete:raise ValueError('Incomplete bundle cannot be used')
    manifest=read(bundle/'bundle_manifest.json')
    if manifest['schema']!='multicamera_ns3_bundle.v1':raise ValueError('Wrong bundle schema')
    for rel,expected in manifest['files'].items():
        p=inside(bundle,rel)
        if p.stat().st_size!=expected['bytes'] or digest(p)!=expected['sha256']:raise ValueError(f'Changed bundle file: {rel}')
    groups=lines(bundle/'event_groups.jsonl');catalog=lines(bundle/'evidence_catalog.jsonl');matrix=lines(bundle/'experiment_matrix.jsonl')
    if len({r['group_id'] for r in groups})!=len(groups) or len({r['case_id'] for r in matrix})!=len(matrix):raise ValueError('Duplicate group/case IDs')
    by_group={g['group_id']:g for g in groups}
    seen=set()
    for r in catalog:
        key=(r['group_id'],r['message_id'])
        if key in seen or r['group_id'] not in by_group:raise ValueError('Duplicate/orphan catalog')
        seen.add(key)
        if r['split']!='train':raise ValueError('Non-train input')
        if r['availability']=='READY':
            p=inside(bundle,r['payload']['path'])
            if p.stat().st_size!=r['payload']['bytes'] or digest(p)!=r['payload']['sha256']:raise ValueError('Payload binding mismatch')
            if finite(r['ready_offset_from_event_ms'])<0:raise ValueError('Negative release offset')
        elif r['availability'] not in ('MISSING_SYNC','NOT_MATERIALIZED_VARIANT') or r['payload'] is not None or r['ready_offset_from_event_ms'] is not None:raise ValueError('Invalid unavailable data')
        if r['codec_dependencies']:raise ValueError('Unexpected codec dependency')
    for case in matrix:
        if case['group_id'] not in by_group or case['e4_mode'] not in MODES:raise ValueError('Invalid experiment case')
    return {'status':'PASS','groups':len(groups),'catalog_rows':len(catalog),'cases':len(matrix),'files_checked':len(manifest['files'])}

def schedule_rows(catalog,case):
    trigger=finite(case['scenario']['trigger_sim_time_ms']);rows=[]
    for r in catalog:
        if r['group_id']!=case['group_id']:continue
        ready=r['availability']=='READY'
        rows.append({'message_id':r['message_id'],'evidence_id':r['evidence_id'],'version':r['version'],
            'ready_sim_time_ms':trigger+finite(r['ready_offset_from_event_ms']) if ready else '',
            'payload_bytes':r['payload']['bytes'] if ready else '', 'mandatory':int(r['evidence_id'] in ('E0','E1')),
            'priority':0 if r['evidence_id']=='E0' else 1 if r['evidence_id']=='E1' else 2,
            'availability':r['availability'],'payload_sha256':r['payload']['sha256'] if ready else ''})
    if not rows:raise ValueError('Empty schedule')
    return rows

def arguments(case,schedule,run_dir,rows):
    s=case['scenario'];speed=finite(s['train_speed_kmh'])/3.6;trigger=finite(s['trigger_sim_time_ms'])
    # Only coordinate construction here. Authoritative deadline is computed inside ns-3.
    conflict=s['train_start_x_m']+speed*trigger/1000+s['train_to_crossing_distance_at_trigger_m']
    last=max(finite(r['ready_sim_time_ms']) for r in rows if r['availability']=='READY')
    sim=max(70.,math.ceil(last/1000)+5.)
    values={'scheduleCsv':str(schedule),'outputPrefix':str(run_dir)+'/', 'e4Mode':case['e4_mode'],
        'simTime':sim,'triggerMs':trigger,'trainSpeedKmh':s['train_speed_kmh'],'trainStartX':s['train_start_x_m'],
        'enbDistance':s['enb_distance_m'],'conflictPointX':format(conflict,'.12f'),'decel':s['brake_deceleration_mps2'],
        'reactionSec':s['reaction_s'],'safetyMarginM':s['safety_margin_m'],'readerSec':s['reader_decision_s'],
        'pacingMs':case['pacing_ms'],'telemetryMs':s['telemetry_ms'],'windowMs':s['goodput_window_ms'],
        'wireDelayMs':s['wire_delay_ms'],'rngSeed':case['rng_seed'],'rngRun':case['rng_run'],
        'datagramBytes':1200,'bandwidthRb':s['bandwidth_rb'],'backgroundEnabled':int(case['background_mbps']>0),
        'backgroundRate':f"{max(case['background_mbps'],1)}Mbps"}
    return ['scratch/lte_railway_multicamera_v1',*[f'--{k}={v}' for k,v in values.items()]]

def validate_result(run_dir,case,expected):
    result=csv_rows(run_dir/'network_result.csv');scenario=read(run_dir/'resolved_scenario.json')
    if not result or tuple(result[0])!=RESULT_FIELDS:raise ValueError('Unexpected result columns')
    exp={r['message_id']:r for r in expected}
    if len(result)!=len(exp) or {r['message_id'] for r in result}!=set(exp):raise ValueError('Missing/duplicate/unexpected result rows')
    deadline=finite(scenario['verification_deadline_sim_time_ms'])
    if abs(finite(scenario['trigger_sim_time_ms'])-case['scenario']['trigger_sim_time_ms'])>1e-6:raise ValueError('Scenario trigger mismatch')
    config=case['scenario']
    for actual,key in (('train_speed_mps','train_speed_kmh'),('brake_deceleration_mps2','brake_deceleration_mps2'),('reaction_s','reaction_s'),('safety_margin_m','safety_margin_m'),('reader_decision_s','reader_decision_s')):
        expected_value=config[key]/3.6 if actual=='train_speed_mps' else config[key]
        if abs(finite(scenario[actual])-expected_value)>1e-6:raise ValueError('Scenario input snapshot mismatch')
    distance=finite(scenario['conflict_point_m'])-finite(scenario['train_position_at_trigger_m'])
    if abs(distance-config['train_to_crossing_distance_at_trigger_m'])>1e-5:raise ValueError('Train-to-crossing distance mismatch')
    if abs(finite(scenario['control_deadline_sim_time_ms'])-deadline-config['reader_decision_s']*1000)>1e-5:raise ValueError('Verification/control deadline inconsistency')
    allowed_status={'READY','MISSING_SYNC','NOT_MATERIALIZED_VARIANT','NOT_SELECTED','DELIVERED','LOCAL_SEND_FAILED','PARTIAL_CANCELED_DEADLINE','CANCELED_DEADLINE','INCOMPLETE_AT_SIM_END','NOT_SENT_AT_SIM_END'}
    for r in result:
        if r['status'] not in allowed_status or r['status']=='READY':raise ValueError('Invalid result status')
        e=exp[r['message_id']];is_selected=selected(e['evidence_id'],case['e4_mode'])
        if r['evidence_id']!=e['evidence_id'] or int(r['version'])!=e['version'] or r['availability']!=e['availability'] or int(r['selected'])!=int(is_selected):raise ValueError('Result identity/selection mismatch')
        if abs(finite(r['verification_deadline_sim_time_ms'])-deadline)>1e-6:raise ValueError('Deadline mismatch')
        for key in ('tx_payload_bytes','rx_payload_bytes','packets_tx','packets_rx','app_header_tx_bytes'):
            if int(r[key])<0:raise ValueError('Negative byte/packet count')
        tx,rx=int(r['tx_payload_bytes']),int(r['rx_payload_bytes'])
        for key in ('first_tx_sim_time_ms','last_tx_sim_time_ms','complete_rx_sim_time_ms'):
            if r[key]:finite(r[key])
        if rx>tx or int(r['packets_rx'])>int(r['packets_tx']) or int(r['app_header_tx_bytes'])!=int(r['packets_tx'])*16:raise ValueError('Byte accounting mismatch')
        if e['availability']!='READY':
            if r['status']!=e['availability'] or tx or rx or int(r['packets_tx']) or int(r['payload_bytes']) or r['ready_sim_time_ms'] or r['deadline_met'] or r['first_tx_sim_time_ms'] or r['last_tx_sim_time_ms'] or r['complete_rx_sim_time_ms']:raise ValueError('Unavailable evidence transmitted')
            continue
        size=int(e['payload_bytes']);ready=finite(e['ready_sim_time_ms'])
        if int(r['payload_bytes'])!=size or tx>size or abs(finite(r['ready_sim_time_ms'])-ready)>1e-6:raise ValueError('Size/ready mismatch')
        if not is_selected:
            if tx or rx or int(r['packets_tx']) or r['status']!='NOT_SELECTED' or r['deadline_met'] or r['first_tx_sim_time_ms'] or r['last_tx_sim_time_ms'] or r['complete_rx_sim_time_ms']:raise ValueError('Unselected evidence sent')
            continue
        if bool(tx)!=bool(r['first_tx_sim_time_ms']) or bool(tx)!=bool(r['last_tx_sim_time_ms']):raise ValueError('Missing/spurious transmission timestamps')
        if tx and (finite(r['last_tx_sim_time_ms'])<finite(r['first_tx_sim_time_ms']) or tx!=min(size,int(r['packets_tx'])*1184)):raise ValueError('Invalid fragment accounting or timestamp order')
        if e['evidence_id'] not in ('E0','E1') and r['last_tx_sim_time_ms'] and finite(r['last_tx_sim_time_ms'])>deadline+1e-6:raise ValueError('Optional fragment submitted after deadline')
        if r['first_tx_sim_time_ms'] and finite(r['first_tx_sim_time_ms'])<ready-1e-6:raise ValueError('Transmit before ready')
        complete=r['status']=='DELIVERED'
        if complete and (rx!=size or int(r['packets_rx'])!=math.ceil(size/1184) or not r['complete_rx_sim_time_ms']):raise ValueError('False completion')
        met=complete and finite(r['complete_rx_sim_time_ms'])<=deadline
        if int(r['deadline_met'])!=int(met):raise ValueError('Deadline result mismatch')
        if r['complete_rx_sim_time_ms'] and (not complete or finite(r['complete_rx_sim_time_ms'])<finite(r['first_tx_sim_time_ms'])):raise ValueError('Invalid receive timing')
        if e['evidence_id'] in ('E0','E1') and r['status'] in ('CANCELED_DEADLINE','PARTIAL_CANCELED_DEADLINE'):raise ValueError('Mandatory data canceled at deadline')
    telemetry=csv_rows(run_dir/'downlink_telemetry.csv')
    if not telemetry:raise ValueError('Missing telemetry')
    for r in telemetry:
        for k in ('sim_time_ms','app_queue_payload_bytes','rolling_evidence_dl_goodput_mbps','evidence_rx_payload_bytes'):
            if finite(r[k])<0:raise ValueError('Negative telemetry')
    return result,scenario,telemetry

def run_cases(bundle,args):
    verify(bundle);cases=lines(bundle/'experiment_matrix.jsonl');catalog=lines(bundle/'evidence_catalog.jsonl')
    stage=args.stage or ['smoke'];known={c['stage'] for c in cases}
    if set(stage)-known:raise ValueError(f'Unknown stages: {set(stage)-known}')
    cases=[c for c in cases if c['stage'] in stage]
    if args.max_runs is not None:
        if args.max_runs<=0:raise ValueError('--max-runs must be positive')
        cases=cases[:args.max_runs]
    ns3=Path(args.ns3_root).expanduser().resolve() if args.ns3_root else None
    if not args.dry_run and (ns3 is None or not (ns3/'ns3').is_file() or not (ns3/'scratch').is_dir()):raise ValueError('--ns3-root must point to ns-3.47 root (not inputs or bundle)')
    results=(Path(args.results_dir).expanduser() if args.results_dir else bundle/'results').resolve()
    if args.dry_run:
        for c in cases:
            directory=results/c['case_id'];rows=schedule_rows(catalog,c)
            print(json.dumps({'case_id':c['case_id'],'argv':arguments(c,directory/'schedule.csv',directory,rows),'schedule_rows':len(rows)},ensure_ascii=False))
        return
    if args.install_sources:
        for name in ('lte_railway_multicamera_v1.cc','e4_downlink_core_v1.h'):
            src=bundle/'ns3'/name;dst=ns3/'scratch'/name
            if dst.exists():
                if digest(dst)!=digest(src):raise FileExistsError(f'Different existing scratch file; preserve it before replacement: {dst}')
            else:
                with src.open('rb') as inp,dst.open('xb') as out:shutil.copyfileobj(inp,out)
    for name in ('lte_railway_multicamera_v1.cc','e4_downlink_core_v1.h'):
        target=ns3/'scratch'/name
        if not target.is_file() or digest(target)!=digest(bundle/'ns3'/name):raise ValueError('Install the matching new sources with --install-sources')
    if args.build:subprocess.run([str(ns3/'ns3'),'build'],cwd=ns3,check=True)
    for i,case in enumerate(cases,1):
        directory=results/case['case_id'];completion=directory/'run_complete.json';rows=schedule_rows(catalog,case)
        if completion.exists() and args.resume:
            receipt=read(completion)
            if receipt['case']!=case or receipt['bundle_manifest_sha256']!=digest(bundle/'bundle_manifest.json'):raise ValueError('Resume case/bundle changed')
            for name,h in receipt['result_hashes'].items():
                if digest(directory/name)!=h:raise ValueError('Completed run changed')
            validate_result(directory,case,rows);print('SKIP verified',case['case_id']);continue
        if directory.exists():raise FileExistsError(f'Existing/partial run: {directory}; choose a NEW --results-dir, do not overwrite')
        directory.mkdir(parents=True);write_csv(directory/'schedule.csv',rows,SCHEDULE_FIELDS)
        argv=arguments(case,directory/'schedule.csv',directory,rows)
        write(directory/'run_request.json',{'case':case,'argv':argv,'bundle_manifest_sha256':digest(bundle/'bundle_manifest.json')})
        print(f'[{i}/{len(cases)}] {case["case_id"]}',flush=True)
        with (directory/'ns3.log').open('x') as log:
            proc=subprocess.run([str(ns3/'ns3'),'run',shlex.join(argv)],cwd=ns3,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            write(directory/'run_failed.json',{'returncode':proc.returncode,'status':'FAILED_NS3','log':'ns3.log'})
            raise RuntimeError(f'ns-3 failed; preserve {directory} and inspect ns3.log')
        result,scenario,_=validate_result(directory,case,rows)
        resolved=[];by_message={r['message_id']:r for r in rows}
        for r in catalog:
            if r['group_id']!=case['group_id']:continue
            transport=by_message[r['message_id']]
            resolved.append({**r,'trigger_sim_time_ms':case['scenario']['trigger_sim_time_ms'],
                'ready_sim_time_ms':transport['ready_sim_time_ms'] if r['availability']=='READY' else None,
                'verification_deadline_sim_time_ms':scenario['verification_deadline_sim_time_ms'],
                'time_basis':'NS3_SIMULATION_ABSOLUTE_MS','selected':selected(r['evidence_id'],case['e4_mode'])})
        write_lines(directory/'resolved_evidence_catalog.jsonl',resolved)
        write(completion,{'status':'PASS_NS3_EXECUTED_AND_VALIDATED','case':case,
            'bundle_manifest_sha256':digest(bundle/'bundle_manifest.json'),
            'result_hashes':{n:digest(directory/n) for n in ('network_result.csv','downlink_telemetry.csv','handover.csv','resolved_scenario.json','resolved_evidence_catalog.jsonl','schedule.csv','run_request.json')}})

def analyze(bundle,results,output):
    verify(bundle)
    if output.exists():raise FileExistsError(output)
    catalog=lines(bundle/'evidence_catalog.jsonl');cases={c['case_id']:c for c in lines(bundle/'experiment_matrix.jsonl')}
    metrics=[];details=[]
    for completion in sorted(results.glob('*/run_complete.json')):
        receipt=read(completion);case=receipt['case'];directory=completion.parent
        if case!=cases.get(case['case_id']) or receipt['bundle_manifest_sha256']!=digest(bundle/'bundle_manifest.json'):raise ValueError('Foreign experiment result')
        for n,h in receipt['result_hashes'].items():
            if digest(directory/n)!=h:raise ValueError('Changed result file')
        rows,scenario,tel=validate_result(directory,case,schedule_rows(catalog,case))
        for evidence in ('E0','E1','E2','E3','E4_LEFT','E4_RIGHT'):
            group=[r for r in rows if r['evidence_id']==evidence];eligible=[r for r in group if r['selected']=='1' and r['availability']=='READY']
            completed=[r for r in eligible if r['status']=='DELIVERED'];met=sum(r['deadline_met']=='1' for r in eligible)
            metrics.append({'case_id':case['case_id'],'stage':case['stage'],'event_id':case['event_id'],'variant':case['variant'],
                'e4_mode':case['e4_mode'],'seed_run':case['rng_run'],'background_mbps':case['background_mbps'],
                'speed_kmh':case['scenario']['train_speed_kmh'],'evidence_id':evidence,'available_selected':len(eligible),
                'unavailable_count':sum(r['availability']!='READY' for r in group),'delivered':len(completed),'deadline_met':met,
                'deadline_completion_rate':met/len(eligible) if eligible else None,
                'tx_payload_bytes':sum(int(r['tx_payload_bytes']) for r in group),'rx_payload_bytes':sum(int(r['rx_payload_bytes']) for r in group),
                'app_header_tx_bytes':sum(int(r['app_header_tx_bytes']) for r in group),
                'queue_payload_bytes_max':max(finite(r['app_queue_payload_bytes']) for r in tel),
                'verification_deadline_sim_time_ms':scenario['verification_deadline_sim_time_ms'],'readability_accuracy':None,'evidence_utility':None})
        details.extend({'case_id':case['case_id'],**r} for r in rows)
    if not metrics:raise ValueError('No completed, validated ns-3 runs to analyze')
    output.mkdir(parents=True);write_csv(output/'metrics_by_case_and_evidence.csv',metrics);write_lines(output/'network_results.jsonl',details)
    write(output/'analysis_manifest.json',{'status':'MEASURED_NS3_TRANSPORT_ONLY','completed_cases':len(metrics)//6,
        'planned_cases':len(cases),'unexecuted_case_ids':sorted(set(cases)-{m['case_id'] for m in metrics}),
        'claim_boundary':'No recognition/reader accuracy, no PPO improvement, no real LTE-R or safety claim. DL queue is application queue, not RLC queue.'})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('verify','list','run','analyze'))
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--ns3-root')
    p.add_argument('--stage',action='append');p.add_argument('--max-runs',type=int);p.add_argument('--dry-run',action='store_true')
    p.add_argument('--install-sources',action='store_true');p.add_argument('--build',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--results-dir');p.add_argument('--output',type=Path)
    a=p.parse_args();bundle=a.bundle.expanduser().resolve(strict=True)
    if a.command=='verify':print(json.dumps(verify(bundle),indent=2))
    elif a.command=='list':
        verify(bundle);print(json.dumps(dict(Counter(c['stage'] for c in lines(bundle/'experiment_matrix.jsonl'))),indent=2))
    elif a.command=='run':run_cases(bundle,a)
    else:
        if a.output is None:p.error('analyze requires new --output directory')
        analyze(bundle,Path(a.results_dir).resolve() if a.results_dir else bundle/'results',a.output.resolve())

if __name__=='__main__':main()
