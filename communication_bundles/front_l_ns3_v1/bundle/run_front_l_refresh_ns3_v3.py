#!/usr/bin/env python3
"""Portable ns-3 runner for continuous one-second E4 refresh (not a PPO policy)."""
from __future__ import annotations
import argparse
from collections import Counter
import math
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
from run_multicamera_ns3_v1 import (read,lines,digest,write,write_lines,write_csv,csv_rows,inside,finite,
    arguments as old_arguments,SCHEDULE_FIELDS as OLD_SCHEDULE,RESULT_FIELDS as OLD_RESULT)

SCHEDULE_FIELDS=OLD_SCHEDULE+('observation_sim_time_ms','freshness_expiry_sim_time_ms')
RESULT_FIELDS=OLD_RESULT+('observation_sim_time_ms','freshness_expiry_sim_time_ms','display_status','cancel_reason','freshness_met')
FILES=('network_result.csv','downlink_telemetry.csv','handover.csv','refresh_delivery.csv','resolved_scenario.json','resolved_evidence_catalog.jsonl','schedule.csv','run_request.json')
SOURCES=('lte_railway_front_l_refresh_v3.cc','front_l_refresh_core_v3.h')

def selected(evidence,mode):
    if mode not in ('NO_E4','FRONT_L'):raise ValueError('Only NO_E4/FRONT_L supported')
    if evidence not in ('E0','E1','E2','E3','E4'):raise ValueError('Unsupported camera/evidence')
    return evidence!='E4' or mode=='FRONT_L'

def check_conditions(groups,catalog):
    by_id={g['group_id']:g for g in groups}
    for g in groups:
        if g['variant']!='ORIGINAL' or g['camera_id']!='front_l' or g['camera_condition_id']!='front_l/ORIGINAL':
            raise ValueError('Unmaterialized or inconsistent camera condition')
    for row in catalog:
        if row['evidence_id'] not in ('E0','E1','E2','E3','E4'):raise ValueError('Unexpected multicamera evidence')
        if row['group_id'] not in by_id:raise ValueError('Orphan camera condition')
        if row['variant']!=by_id[row['group_id']]['variant']:raise ValueError('Mixed condition variants')
        if row['evidence_id'] in ('E2','E3','E4') and (row.get('camera_id')!='front_l' or row.get('camera_condition_id')!=by_id[row['group_id']]['camera_condition_id']):
            raise ValueError('E2/E3/E4 camera condition mismatch')

def refresh(row):return row['evidence_id'] in ('E4',)

def schedule_rows(catalog,case):
    trigger=finite(case['scenario']['trigger_sim_time_ms']);budget=finite(case['freshness_budget_ms'])
    if budget<=0:raise ValueError('Freshness budget must be positive')
    rows=[]
    for r in catalog:
        if r['group_id']!=case['group_id']:continue
        available=r['availability']=='READY';e4=refresh(r)
        mode=case.get('e4_ready_model','RGB_BUFFER_PROFILE_MEDIAN')
        offset=r.get('ready_models_offset_ms',{}).get(mode,r['ready_offset_from_event_ms'])
        if available and e4 and 'ready_models_offset_ms' in r and mode not in r['ready_models_offset_ms']:raise ValueError('Unknown readiness model')
        rows.append({'message_id':r['message_id'],'evidence_id':r['evidence_id'],'version':r['version'],
            'ready_sim_time_ms':trigger+finite(offset) if available else '',
            'payload_bytes':r['payload']['bytes'] if available else '',
            'mandatory':int(r['evidence_id'] in ('E0','E1')),
            'priority':0 if r['evidence_id']=='E0' else 1 if r['evidence_id']=='E1' else 3 if e4 else 2,
            'availability':r['availability'],'payload_sha256':r['payload']['sha256'] if available else '',
            'observation_sim_time_ms':trigger+r['latest_observation_offset_ms'] if e4 and available else '',
            'freshness_expiry_sim_time_ms':trigger+r['window_end_offset_ms']+budget if e4 else ''})
    if not rows:raise ValueError('Empty group')
    return rows

def arguments(case,schedule,directory,rows):
    args=old_arguments(case,schedule,directory,rows)
    args[0]='scratch/lte_railway_front_l_refresh_v3'
    last=max([r['ready_sim_time_ms'] for r in rows if r['availability']=='READY']+
        [r['freshness_expiry_sim_time_ms'] for r in rows if refresh(r)])
    args=[f'--simTime={max(70.,math.ceil(last/1000)+5.)}' if a.startswith('--simTime=') else a for a in args]
    return args

def schedule_only_source(bundle,manifest):
    """Validate the explicit byte-count-only export; never pretend media exists locally."""
    if manifest.get('payload_files_included') is not False:
        raise ValueError('Schedule-only contract must explicitly omit media payload files')
    source_path=inside(bundle,manifest['source_manifest_path'])
    if digest(source_path)!=manifest['source_bundle_manifest_sha256']:
        raise ValueError('Source manifest binding mismatch')
    source=read(source_path)
    if source.get('schema')!='front_l_refresh_ns3_bundle.v3':
        raise ValueError('Expected a full measured front_l source bundle')
    # A local edit to bytes, ready times, scenarios or transport source cannot silently change
    # the frozen experiment. A changed experiment must be exported as a new version.
    for rel in ('event_groups.jsonl','evidence_catalog.jsonl','experiment_matrix.jsonl',
                'ns3/lte_railway_front_l_refresh_v3.cc','ns3/front_l_refresh_core_v3.h'):
        path=inside(bundle,rel);expected=source['files'][rel]
        if path.stat().st_size!=expected['bytes'] or digest(path)!=expected['sha256']:
            raise ValueError(f'Schedule-only input differs from measured source: {rel}')
    return source

def verify_payload_reference(row,source):
    payload=row['payload'];expected=source['files'].get(payload['path'])
    if expected is None or payload['bytes']!=expected['bytes'] or payload['sha256']!=expected['sha256']:
        raise ValueError('Payload byte/hash reference differs from measured source')
    if not isinstance(payload['bytes'],int) or isinstance(payload['bytes'],bool) or payload['bytes']<=0:
        raise ValueError('Invalid measured payload byte count')

def verify(bundle,allow_incomplete=False):
    if (bundle/'.incomplete').exists() and not allow_incomplete:raise ValueError('Incomplete bundle')
    manifest=read(bundle/'bundle_manifest.json')
    if manifest['schema'] not in ('front_l_refresh_ns3_bundle.v3','front_l_refresh_ns3_schedule.v1'):raise ValueError('Wrong contract')
    for rel,expected in manifest['files'].items():
        p=inside(bundle,rel)
        if p.stat().st_size!=expected['bytes'] or digest(p)!=expected['sha256']:raise ValueError(f'Changed file: {rel}')
    source=schedule_only_source(bundle,manifest) if manifest['schema']=='front_l_refresh_ns3_schedule.v1' else None
    catalog=lines(bundle/'evidence_catalog.jsonl');groups=lines(bundle/'event_groups.jsonl');cases=lines(bundle/'experiment_matrix.jsonl')
    if len({g['group_id'] for g in groups})!=len(groups) or len({c['case_id'] for c in cases})!=len(cases):raise ValueError('Duplicate groups/cases')
    check_conditions(groups,catalog)
    gids={g['group_id'] for g in groups};seen=set();versions=set()
    for r in catalog:
        if r['message_id'] in seen or r['group_id'] not in gids or r['split']!='train':raise ValueError('Duplicate/orphan/nontrain evidence')
        seen.add(r['message_id'])
        key=(r['group_id'],r['evidence_id'],r['version'])
        if key in versions or r['version']<1:raise ValueError('Duplicate/invalid evidence version')
        versions.add(key)
        if r['codec_dependencies']:raise ValueError('Unexpected codec dependency')
        if r['availability']=='READY':
            if source is None:
                p=inside(bundle,r['payload']['path'])
                if p.stat().st_size!=r['payload']['bytes'] or digest(p)!=r['payload']['sha256']:raise ValueError('Payload mismatch')
            else:verify_payload_reference(r,source)
            if finite(r['ready_offset_from_event_ms'])<0:raise ValueError('Negative readiness')
            if refresh(r) and (finite(r['latest_observation_offset_ms'])>r['ready_offset_from_event_ms'] or r['window_end_offset_ms']>r['ready_offset_from_event_ms']):raise ValueError('Look-ahead video availability')
        elif r['availability'] not in ('MISSING_SYNC','TOO_SHORT_FOR_VIDEO') or r['payload'] is not None or r['ready_offset_from_event_ms'] is not None:raise ValueError('Unavailable payload fabricated')
    for case in cases:
        if case['group_id'] not in gids:raise ValueError('Orphan case')
        selected('E0',case['e4_mode']);schedule_rows(catalog,case)
    for gid in gids:
        for eid in ('E0','E1','E2','E3','E4'):
            current=sorted(r['version'] for r in catalog if r['group_id']==gid and r['evidence_id']==eid)
            if not current or current!=list(range(1,len(current)+1)):raise ValueError('Missing evidence version')
            if not eid.startswith('E4') and len(current)!=1:raise ValueError('Expected one unchanged E0-E3 anchor')
    result={'status':'PASS','events':len(groups),'catalog_rows':len(catalog),'cases':len(cases),'files_checked':len(manifest['files'])}
    if source is not None:
        result.update(payload_materialization='OMITTED_FOR_BYTE_COUNT_SIMULATION',payload_files_checked=0,
            measured_payload_references_checked=sum(r['availability']=='READY' for r in catalog),
            claim='Source-manifest-bound measured bytes/timing only; no local image/video decode or visualization')
    return result

def validate_result(directory,case,expected):
    result=csv_rows(directory/'network_result.csv');scenario=read(directory/'resolved_scenario.json')
    if not result or tuple(result[0])!=RESULT_FIELDS:raise ValueError('Wrong output columns')
    exp={r['message_id']:r for r in expected}
    if len(exp)!=len(expected) or len(result)!=len(exp) or {r['message_id'] for r in result}!=set(exp):raise ValueError('Duplicate/missing results')
    config=case['scenario'];deadline=finite(scenario['verification_deadline_sim_time_ms']);trigger=config['trigger_sim_time_ms']
    if abs(finite(scenario['trigger_sim_time_ms'])-trigger)>1e-6:raise ValueError('Trigger mismatch')
    for actual,key in (('train_speed_mps','train_speed_kmh'),('brake_deceleration_mps2','brake_deceleration_mps2'),('reaction_s','reaction_s'),('safety_margin_m','safety_margin_m'),('reader_decision_s','reader_decision_s')):
        value=config[key]/3.6 if actual=='train_speed_mps' else config[key]
        if abs(finite(scenario[actual])-value)>1e-6:raise ValueError('Scenario mismatch')
    distance=finite(scenario['conflict_point_m'])-finite(scenario['train_position_at_trigger_m'])
    if abs(distance-config['train_to_crossing_distance_at_trigger_m'])>1e-5:raise ValueError('Scenario distance mismatch')
    if abs(finite(scenario['control_deadline_sim_time_ms'])-deadline-config['reader_decision_s']*1000)>1e-5:raise ValueError('Deadline mismatch')
    statuses={'MISSING_SYNC','TOO_SHORT_FOR_VIDEO','NOT_SELECTED','DELIVERED','LOCAL_SEND_FAILED','PARTIAL_CANCELED_DEADLINE','CANCELED_DEADLINE','INCOMPLETE_AT_SIM_END','NOT_SENT_AT_SIM_END'}
    for r in result:
        e=exp[r['message_id']];chosen=selected(e['evidence_id'],case['e4_mode']);available=e['availability']=='READY';e4=refresh(e)
        if r['status'] not in statuses or r['evidence_id']!=e['evidence_id'] or int(r['version'])!=e['version'] or r['availability']!=e['availability'] or int(r['selected'])!=int(chosen):raise ValueError('Result binding mismatch')
        for key in ('ready_sim_time_ms','first_tx_sim_time_ms','last_tx_sim_time_ms','complete_rx_sim_time_ms','observation_sim_time_ms','freshness_expiry_sim_time_ms'):
            if r[key]:finite(r[key])
        for key in ('ready_sim_time_ms','observation_sim_time_ms','freshness_expiry_sim_time_ms'):
            if bool(str(e[key]))!=bool(r[key]) or (e[key]!='' and abs(finite(r[key])-e[key])>1e-5):raise ValueError('Timing binding mismatch')
        if abs(finite(r['verification_deadline_sim_time_ms'])-deadline)>1e-5:raise ValueError('Verification binding mismatch')
        size=int(e['payload_bytes']) if available else 0;tx=int(r['tx_payload_bytes']);rx=int(r['rx_payload_bytes']);pt=int(r['packets_tx']);pr=int(r['packets_rx'])
        if int(r['payload_bytes'])!=size or not 0<=rx<=tx<=size or not 0<=pr<=pt or int(r['app_header_tx_bytes'])!=16*pt:raise ValueError('Byte accounting mismatch')
        if tx!=min(size,pt*1184) or (pt>math.ceil(size/1184)):raise ValueError('Fragment accounting mismatch')
        if not available or not chosen:
            if tx or rx or pt or r['first_tx_sim_time_ms'] or r['last_tx_sim_time_ms'] or r['complete_rx_sim_time_ms'] or r['deadline_met'] or r['freshness_met']:raise ValueError('Unselected/missing evidence sent')
            if r['status']!=(e['availability'] if not available else 'NOT_SELECTED'):raise ValueError('Wrong unavailable status')
            continue
        expiry=e['freshness_expiry_sim_time_ms'] if e4 else deadline
        if bool(tx)!=bool(r['first_tx_sim_time_ms']) or bool(tx)!=bool(r['last_tx_sim_time_ms']):raise ValueError('Transmit time missing')
        if tx and (finite(r['first_tx_sim_time_ms'])<e['ready_sim_time_ms']-1e-6 or finite(r['last_tx_sim_time_ms'])<finite(r['first_tx_sim_time_ms'])):raise ValueError('Early/reversed send')
        if not e['mandatory'] and tx and finite(r['last_tx_sim_time_ms'])>expiry+1e-6:raise ValueError('Expired optional fragment sent')
        complete=r['status']=='DELIVERED'
        if complete and (rx!=size or pr!=math.ceil(size/1184) or not r['complete_rx_sim_time_ms']):raise ValueError('False complete')
        if r['complete_rx_sim_time_ms'] and (not complete or finite(r['complete_rx_sim_time_ms'])<finite(r['first_tx_sim_time_ms'])):raise ValueError('Bad receive time')
        if e4:
            if r['deadline_met']:raise ValueError('E4 freshness confused with verification deadline')
            if r['display_status'] not in ('DISPLAYED','STALE_EXPIRED','STALE_OUT_OF_ORDER','NOT_DISPLAYED'):raise ValueError('Bad display disposition')
            shown=r['display_status']=='DISPLAYED'
            if shown and (not complete or finite(r['complete_rx_sim_time_ms'])>expiry+1e-6):raise ValueError('Stale/partial video shown')
            if int(r['freshness_met'])!=int(shown):raise ValueError('Freshness result mismatch')
        elif r['freshness_met'] or int(r['deadline_met'])!=int(complete and finite(r['complete_rx_sim_time_ms'])<=deadline):raise ValueError('Wrong deadline result')
        if e['mandatory'] and r['cancel_reason']:raise ValueError('Mandatory evidence canceled')
    telemetry=csv_rows(directory/'downlink_telemetry.csv');delivery=csv_rows(directory/'refresh_delivery.csv')
    if not telemetry:raise ValueError('Missing telemetry')
    for row in telemetry:
        if not {'front_l_display_version','front_l_aoi_ms','front_l_update_gap_ms'}.issubset(row):
            raise ValueError('Missing single front_l telemetry columns')
        version=int(row['front_l_display_version'])
        if version<0 or (version==0 and (row['front_l_aoi_ms'] or row['front_l_update_gap_ms'])):
            raise ValueError('Fabricated pre-display telemetry')
        if version>0 and (not row['front_l_aoi_ms'] or not row['front_l_update_gap_ms']):
            raise ValueError('Missing displayed-video telemetry')
        for k in ('sim_time_ms','app_queue_payload_bytes','rolling_evidence_dl_goodput_mbps','evidence_rx_payload_bytes'):
            if finite(row[k])<0:raise ValueError('Invalid telemetry')
        for k in ('front_l_aoi_ms','front_l_update_gap_ms'):
            if row.get(k) and finite(row[k])<0:raise ValueError('Negative AoI/update age')
    completed_e4={r['message_id']:r for r in result if refresh(r) and r['status']=='DELIVERED'}
    if len(delivery)!=len(completed_e4) or {r['message_id'] for r in delivery}!=set(completed_e4):raise ValueError('Missing/duplicate refresh receipt')
    for camera in ('E4',):
        previous=0
        for row in sorted((r for r in delivery if r['evidence_id']==camera),key=lambda r:float(r['complete_rx_sim_time_ms'])):
            source=completed_e4[row['message_id']]
            for k in ('evidence_id','version','display_status','complete_rx_sim_time_ms','observation_sim_time_ms','freshness_expiry_sim_time_ms'):
                if row[k]!=source[k]:raise ValueError('Refresh delivery mismatch')
            if row['display_status']=='DISPLAYED':
                if int(row['version'])<=previous:raise ValueError('Displayed stale version')
                previous=int(row['version'])
    return result,scenario,telemetry,delivery

def checked_receipt(directory,case,bundle):
    receipt=read(directory/'run_complete.json')
    if receipt.get('status')!='PASS_NS3_EXECUTED_AND_VALIDATED' or receipt.get('test_fixture') or receipt['case']!=case or receipt['bundle_manifest_sha256']!=digest(bundle/'bundle_manifest.json'):raise ValueError('Wrong execution receipt')
    if set(receipt['result_hashes'])!=set(FILES):raise ValueError('Incomplete result hash binding')
    for name,h in receipt['result_hashes'].items():
        if digest(directory/name)!=h:raise ValueError('Result altered')

def run_cases(bundle,args):
    verify(bundle);catalog=lines(bundle/'evidence_catalog.jsonl');cases=lines(bundle/'experiment_matrix.jsonl')
    stages=args.stage or ['smoke']
    if set(stages)-{c['stage'] for c in cases}:raise ValueError('Unknown stage')
    cases=[c for c in cases if c['stage'] in stages]
    if args.max_runs is not None:
        if args.max_runs<1:raise ValueError('Positive max-runs required')
        cases=cases[:args.max_runs]
    results=Path(args.results_dir).resolve() if args.results_dir else bundle/'results'
    if args.dry_run:
        for c in cases:
            d=results/c['case_id'];print(shlex.join(arguments(c,d/'schedule.csv',d,schedule_rows(catalog,c))))
        return
    ns3=Path(args.ns3_root).expanduser().resolve() if args.ns3_root else None
    if ns3 is None or not (ns3/'ns3').is_file() or not (ns3/'scratch').is_dir():raise ValueError('Set --ns3-root to local ns-3.47 root')
    for name in SOURCES:
        src=bundle/'ns3'/name;target=ns3/'scratch'/name
        if not target.exists() and args.install_sources:
            with src.open('rb') as inp,target.open('xb') as out:shutil.copyfileobj(inp,out)
        if not target.exists() or digest(target)!=digest(src):raise ValueError('Install matching new source; existing different files are never overwritten')
    if args.build:subprocess.run([str(ns3/'ns3'),'build'],cwd=ns3,check=True)
    for i,case in enumerate(cases,1):
        d=results/case['case_id'];rows=schedule_rows(catalog,case)
        if (d/'run_complete.json').exists() and args.resume:
            checked_receipt(d,case,bundle);validate_result(d,case,rows);print('SKIP verified',case['case_id']);continue
        if d.exists():raise FileExistsError(f'Partial/existing run retained: {d}; use a new --results-dir')
        d.mkdir(parents=True);write_csv(d/'schedule.csv',rows,SCHEDULE_FIELDS);argv=arguments(case,d/'schedule.csv',d,rows)
        write(d/'run_request.json',{'case':case,'argv':argv,'bundle_manifest_sha256':digest(bundle/'bundle_manifest.json')})
        print(f'[{i}/{len(cases)}] {case["case_id"]}',flush=True)
        with (d/'ns3.log').open('x') as log:proc=subprocess.run([str(ns3/'ns3'),'run',shlex.join(argv)],cwd=ns3,stdout=log,stderr=subprocess.STDOUT)
        if proc.returncode:
            write(d/'run_failed.json',{'returncode':proc.returncode,'status':'FAILED_NS3'});raise RuntimeError(f'Inspect {d}/ns3.log')
        _,scenario,_,_=validate_result(d,case,rows);by_id={r['message_id']:r for r in rows}
        resolved=[]
        for r in catalog:
            if r['group_id']!=case['group_id']:continue
            s=by_id[r['message_id']]
            resolved.append({**r,'trigger_sim_time_ms':case['scenario']['trigger_sim_time_ms'],
                'e4_ready_model':case['e4_ready_model'] if refresh(r) else None,
                'ready_sim_time_ms':s['ready_sim_time_ms'] or None,'observation_sim_time_ms':s['observation_sim_time_ms'] or None,
                'freshness_expiry_sim_time_ms':s['freshness_expiry_sim_time_ms'] or None,
                'verification_deadline_sim_time_ms':scenario['verification_deadline_sim_time_ms'],
                'effective_deadline_type':'E4_FRESHNESS' if refresh(r) else 'KINEMATIC_VERIFICATION',
                'selected':selected(r['evidence_id'],case['e4_mode'])})
        write_lines(d/'resolved_evidence_catalog.jsonl',resolved)
        write(d/'run_complete.json',{'status':'PASS_NS3_EXECUTED_AND_VALIDATED','case':case,
            'bundle_manifest_sha256':digest(bundle/'bundle_manifest.json'),'result_hashes':{f:digest(d/f) for f in FILES}})

def percentile(values,p):
    if not values:return None
    values=sorted(values);x=(len(values)-1)*p;lo=math.floor(x);hi=math.ceil(x)
    return values[lo]+(values[hi]-values[lo])*(x-lo)

def analyze(bundle,results,output):
    verify(bundle)
    if output.exists():raise FileExistsError(output)
    catalog=lines(bundle/'evidence_catalog.jsonl');cases={c['case_id']:c for c in lines(bundle/'experiment_matrix.jsonl')}
    metrics=[];updates=[];done=[]
    for receipt in sorted(results.glob('*/run_complete.json')):
        case=read(receipt)['case'];d=receipt.parent
        if cases.get(case['case_id'])!=case:raise ValueError('Foreign run')
        checked_receipt(d,case,bundle);rows,scenario,tel,delivery=validate_result(d,case,schedule_rows(catalog,case));done.append(case['case_id'])
        for eid in ('E0','E1','E2','E3','E4'):
            group=[r for r in rows if r['evidence_id']==eid];eligible=[r for r in group if r['selected']=='1' and r['availability']=='READY']
            metrics.append({'case_id':case['case_id'],'evidence_id':eid,'e4_mode':case['e4_mode'],'background_mbps':case['background_mbps'],'pacing_ms':case['pacing_ms'],
                'e4_ready_model':case['e4_ready_model'],'available_selected':len(eligible),'missing':sum(r['availability']!='READY' for r in group),
                'delivered':sum(r['status']=='DELIVERED' for r in eligible),'deadline_met':sum(r['deadline_met']=='1' for r in eligible) if not eid.startswith('E4') else None,
                'freshness_met':sum(r['freshness_met']=='1' for r in eligible) if eid.startswith('E4') else None,
                'tx_bytes':sum(int(r['tx_payload_bytes']) for r in group),'rx_bytes':sum(int(r['rx_payload_bytes']) for r in group),
                'replaced_refreshes':sum(r['cancel_reason']=='REPLACED_BY_NEWER_REFRESH' for r in group)})
            if not eid.startswith('E4'):continue
            local=[r for r in catalog if r['group_id']==case['group_id'] and r['evidence_id']==eid]
            start=case['scenario']['trigger_sim_time_ms']+min(r['window_end_offset_ms'] for r in local)
            end=case['scenario']['trigger_sim_time_ms']+max(r['window_end_offset_ms'] for r in local)+case['freshness_budget_ms']
            window=[r for r in tel if start<=float(r['sim_time_ms'])<=end];side='front_l'
            aoi=[finite(r[side+'_aoi_ms']) for r in window if r.get(side+'_aoi_ms')]
            not_updated=sum(not r.get(side+'_update_gap_ms') or finite(r[side+'_update_gap_ms'])>1000 for r in window)
            chosen=selected(eid,case['e4_mode'])
            updates.append({'case_id':case['case_id'],'camera':side,'selected':chosen,'freshness_budget_ms':case['freshness_budget_ms'],'e4_ready_model':case['e4_ready_model'],
                'monitor_start_ms':start,'monitor_end_ms':end,'aoi_mean_ms':statistics.mean(aoi) if aoi and chosen else None,
                'aoi_p95_ms':percentile(aoi,.95) if chosen else None,'no_update_for_over_1s_fraction':not_updated/len(window) if window and chosen else None,
                'startup_no_display_samples':sum(not r.get(side+'_aoi_ms') for r in window) if chosen else None,
                'displayed_updates':sum(r['display_status']=='DISPLAYED' for r in eligible),'expected_available_updates':len(eligible),
                'interpretation':'transport completion proxy; no decode/playback/reader measurement'})
    if not metrics:raise ValueError('No completed measured runs')
    output.mkdir(parents=True);write_csv(output/'evidence_delivery_metrics.csv',metrics);write_csv(output/'refresh_metrics.csv',updates)
    write(output/'analysis_manifest.json',{'completed_cases':done,'unexecuted':sorted(set(cases)-set(done)),
        'claim':'NS3 transport only; AoI from last frame observation, update gap from reception; no image utility or PPO claim'})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('verify','list','run','analyze'))
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--ns3-root')
    p.add_argument('--stage',action='append');p.add_argument('--max-runs',type=int);p.add_argument('--dry-run',action='store_true')
    p.add_argument('--install-sources',action='store_true');p.add_argument('--build',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--results-dir');p.add_argument('--output',type=Path)
    a=p.parse_args();bundle=a.bundle.resolve()
    if a.command=='verify':print(verify(bundle))
    elif a.command=='list':verify(bundle);print(dict(Counter(c['stage'] for c in lines(bundle/'experiment_matrix.jsonl'))))
    elif a.command=='run':run_cases(bundle,a)
    else:
        if a.output is None:p.error('analyze requires a new --output')
        analyze(bundle,Path(a.results_dir).resolve() if a.results_dir else bundle/'results',a.output.resolve())

if __name__=='__main__':main()
