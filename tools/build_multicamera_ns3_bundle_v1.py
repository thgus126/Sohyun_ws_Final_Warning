#!/usr/bin/env python3
"""Build a portable, no-clobber ns-3 DL baseline bundle from frozen train evidence."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile
import sys

ROOT=Path(__file__).resolve().parents[1]
from run_multicamera_ns3_v1 import read,lines,digest,write,write_lines,verify,inside

DEFAULT_SCENARIO={
    'schema':'railway_communication_scenario.v1','assumptions_status':'ILLUSTRATIVE_RESEARCH_INPUTS_NOT_MEASURED_OR_STANDARD',
    'trigger_sim_time_ms':35000.0,'train_speed_kmh':100.0,'train_start_x_m':-300.0,
    'train_to_crossing_distance_at_trigger_m':1000.0,'brake_deceleration_mps2':0.8,
    'reaction_s':1.0,'safety_margin_m':25.0,'reader_decision_s':1.5,
    'enb_distance_m':1200.0,'bandwidth_rb':50,'wire_delay_ms':5.0,'telemetry_ms':5.0,'goodput_window_ms':500.0}

def fingerprint(p):
    stat=p.stat();return {'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'sha256':digest(p)}

def build(output,archive=False):
    output=output.resolve()
    if output.exists():raise FileExistsError(output)
    original=ROOT/'outputs/communication/train_multi_event_communication_dataset_v2'
    multi=ROOT/'outputs/communication/train_multicamera_e4_dataset_v1'
    if (multi/'.incomplete').exists():raise ValueError('Multicamera source is incomplete')
    events=lines(original/'events.jsonl');frozen={r['event_id']:r for r in lines(original/'evidence_catalog.jsonl')}
    samples=lines(multi/'samples.jsonl');cameras=lines(multi/'evidence_catalog.jsonl')
    if len(events)!=30 or any(e['split']!='train' for e in events):raise ValueError('Expected frozen 30 train events')
    before={}
    def remember(path):
        path=path.resolve(strict=True)
        if str(path) not in before:before[str(path)]=fingerprint(path)
        return path
    for p in (original/'events.jsonl',original/'evidence_catalog.jsonl',original/'dataset_manifest.json',multi/'dataset_manifest.json',multi/'samples.jsonl',multi/'evidence_catalog.jsonl',multi/'assets.jsonl',Path(__file__),ROOT/'tools/run_multicamera_ns3_v1.py',ROOT/'ns3_integration/lte_railway_multicamera_v1.cc',ROOT/'ns3_integration/e4_downlink_core_v1.h'):
        remember(p)
    output.mkdir(parents=True);write(output/'.incomplete',{'status':'BUILDING'})
    copied={}
    def copy_payload(source,descriptor=None,relative=None):
        source=remember(source);fp=before[str(source)]
        if descriptor and (fp['bytes']!=descriptor.get('bytes',descriptor.get('byte_size')) or fp['sha256']!=descriptor['sha256']):raise ValueError(f'Source artifact mismatch: {source}')
        rel=relative or f"payloads/by_sha256/{fp['sha256']}{''.join(source.suffixes)}"
        target=output/rel
        if rel not in copied:
            target.parent.mkdir(parents=True,exist_ok=True)
            with source.open('rb') as inp,target.open('xb') as out:shutil.copyfileobj(inp,out)
            if digest(target)!=fp['sha256']:raise ValueError('Copy checksum mismatch')
            copied[rel]=fp['sha256']
        elif copied[rel]!=fp['sha256']:raise ValueError('Conflicting output path')
        return {'path':rel,'bytes':fp['bytes'],'sha256':fp['sha256']}
    groups=[];catalog=[];legacy=[]
    for event in events:
        event_id=event['event_id'];source=frozen[event_id]
        available_variants=sorted({s['variant'] for s in samples if s['event_id']==event_id})
        for variant in available_variants:
            group_id=f"group_{len(groups)+1:03d}"
            views=[v for v in cameras if v['event_id']==event_id and v['variant']==variant]
            anchor=next(s for s in samples if s['event_id']==event_id and s['variant']==variant and s['is_trigger_anchor'])
            group={'group_id':group_id,'event_id':event_id,'sequence':event['sequence'],'variant':variant,
                'split':'train','partition_role':'COMMUNICATION_DEVELOPMENT_ONLY','trigger_observation_timestamp_ns':event['observation_trigger_timestamp_ns'],
                'anchor_sample_id':anchor['sample_id'],'camera_refresh_count':len(views)//3,
                'perception_semantics':'FROZEN_BEFORE_SYNTHETIC_DEGRADATION_NOT_RERUN',
                'e2_representation':'CURRENT_PRIMARY_CAMERA_JPEG_NOT_SAM3_OVERLAY',
                'e3_variant_rule':'ORIGINAL_STANDALONE_CLIP_ONLY; synthetic clip unavailable'}
            groups.append(group)
            def add(evidence,version,availability,payload,offset,**extra):
                if offset is not None and (not math.isfinite(offset) or offset<0):raise ValueError('Invalid ready offset')
                catalog.append({'schema':'multicamera_transport_evidence.v1','group_id':group_id,'event_id':event_id,
                    'message_id':f'{group_id}-{evidence}-v{version:03d}','evidence_id':evidence,'version':version,'variant':variant,
                    'split':'train','sequence_group':event['sequence'],'availability':availability,'payload':payload,
                    'ready_offset_from_event_ms':offset,'trigger_sim_time_ms':None,'ready_sim_time_ms':None,
                    'verification_deadline_sim_time_ms':None,'time_mapping_status':'RESOLVE_AT_LOCAL_NS3_RUN',
                    'selection_role':'FIXED_MANDATORY' if evidence=='E0' else 'FIXED_FALLBACK' if evidence=='E1' else 'EXPERIMENT_FIXED_BASELINE_NOT_PPO',
                    'codec_dependencies':[],**extra})
            for r in source['evidence_versions']:
                eid=r['evidence_id']
                if eid=='E4':continue # the old unmaterialized stream is not the new E4 still contract
                if eid=='E2':
                    if variant=='ORIGINAL':
                        legacy.append({'event_id':event_id,'evidence_id':'FROZEN_E2_SAM3_REFERENCE_ONLY',
                            'payload':copy_payload(inside(original,r['artifact']['path']),r['artifact']),
                            'transmitted_in_this_experiment':False})
                    continue
                if eid=='E3' and variant!='ORIGINAL':
                    add('E3',1,'NOT_MATERIALIZED_VARIANT',None,None,reason='NO_MATCHING_SYNTHETIC_CLIP; do not transmit clean E3 as degraded evidence')
                    continue
                if not r['artifact'] or r['codec_dependencies']:raise ValueError('Required frozen standalone artifact missing/dependent')
                artifact=copy_payload(inside(original,r['artifact']['path']),r['artifact'])
                if eid=='E0':
                    parsed=json.loads(gzip.decompress(inside(original,r['artifact']['path']).read_bytes()))
                    detail=parsed['detail_ref'];copy_payload(inside(original,detail),relative=detail)
                if eid=='E3':
                    receipt_path=inside(original,r['artifact']['path']).parent/'receipt.json';remember(receipt_path)
                    receipt=read(receipt_path)
                    if abs(receipt['capture_duration_ms']+receipt['measured_encode_time_ms']-r['ready_offset_ms'])>1e-6:raise ValueError('E3 capture/encode readiness mismatch')
                add(eid,1,'READY',artifact,float(r['ready_offset_ms']),format=r['format'],
                    timing_source='FROZEN_SINGLE_PASS_STANDALONE_CAPTURE_PLUS_ENCODING' if eid=='E3' else 'FROZEN_MATERIALIZER_MEASUREMENT')
            for v in views:
                camera=v['camera_id']
                if camera=='front_l' and v['sample_id']!=anchor['sample_id']:continue
                eid={'front_l':'E2','front_left':'E4_LEFT','front_right':'E4_RIGHT'}[camera]
                if v['generation_status']!='MATERIALIZED':
                    if v['generation_status']!='NOT_AVAILABLE_MISSING_SYNC':raise ValueError('Unexpected camera generation failure; cannot skip')
                    add(eid,v['evidence_version'],'MISSING_SYNC',None,None,camera_id=camera,sample_id=v['sample_id'],observation_timestamp_ns=None)
                    continue
                elapsed=sum(float(v['generation_ms'][k]) for k in ('decode','transform','resize_encode'))
                observation_delta=(v['observation_timestamp_ns']-event['observation_trigger_timestamp_ns'])/1e6
                # Evidence captured just before a trigger may be available then, but cannot be sent for an event not yet released.
                ready=max(0.0,observation_delta)+elapsed
                artifact=copy_payload(inside(multi,v['payload']['path']),v['payload'])
                add(eid,v['evidence_version'],'READY',artifact,ready,camera_id=camera,sample_id=v['sample_id'],
                    observation_timestamp_ns=v['observation_timestamp_ns'],observation_delta_from_event_ms=observation_delta,
                    measured_generation_ms=elapsed,format='JPEG_640_Q60',timing_source='SINGLE_PASS_CPU_NOT_RUNTIME_BENCHMARK',
                    mapping_formula='max(0, raw_camera_timestamp - event_trigger_timestamp) + decode + transform + encode')
    stress_events={g['event_id'] for g in groups if g['variant']!='ORIGINAL'}
    cases=[]
    def add_case(stage,g,mode,seed,load=20,pacing=1,distance=1000):
        scenario={**DEFAULT_SCENARIO,'train_to_crossing_distance_at_trigger_m':float(distance)}
        cases.append({'case_id':f'{stage}-{g["group_id"]}-{mode.lower()}-s{seed}-l{load}-p{pacing}-d{distance}',
            'stage':stage,'group_id':g['group_id'],'event_id':g['event_id'],'variant':g['variant'],'e4_mode':mode,
            'rng_seed':12345,'rng_run':seed,'background_mbps':load,'pacing_ms':pacing,'scenario':scenario})
    example=next(g for g in groups if g['sequence']=='0807_16' and g['anchor_sample_id']=='0807_16_000238' and g['variant']=='ORIGINAL')
    for mode in ('NO_E4','LEFT','RIGHT','BOTH'):add_case('smoke',example,mode,1)
    for g in groups:
        if g['variant']=='ORIGINAL':
            for mode in ('NO_E4','LEFT','RIGHT','BOTH'):
                for seed in (1,2,3):add_case('baseline_original',g,mode,seed)
        if g['event_id'] in stress_events:
            for mode in ('NO_E4','LEFT','RIGHT','BOTH'):
                for seed in (1,2,3):
                    add_case('synthetic_stress',g,mode,seed)
                    if g['variant']=='ORIGINAL':
                        for load in (0,20):
                            for pacing in (1,5):add_case('load_pacing',g,mode,seed,load,pacing)
                        for distance in (400,700,1000):add_case('deadline_sensitivity',g,mode,seed,distance=distance)
    write_lines(output/'event_groups.jsonl',groups);write_lines(output/'evidence_catalog.jsonl',catalog)
    write_lines(output/'experiment_matrix.jsonl',cases);write_lines(output/'frozen_e2_sidecars.jsonl',legacy)
    write(output/'scenario_template.json',DEFAULT_SCENARIO)
    for name,source in [('run_multicamera_ns3_v1.py',ROOT/'tools/run_multicamera_ns3_v1.py'),
                        ('ns3/lte_railway_multicamera_v1.cc',ROOT/'ns3_integration/lte_railway_multicamera_v1.cc'),
                        ('ns3/e4_downlink_core_v1.h',ROOT/'ns3_integration/e4_downlink_core_v1.h')]:
        copy_payload(source,relative=name)
    write(output/'model_registry.json',{'schema':'multicamera_experiment_models.v1','lightgbm':'NOT_ATTACHED_INCOMPATIBLE_WITH_NEW_E4_CONTRACT',
        'masked_ppo':'NOT_ATTACHED_NO_TRAINED_MULTICAMERA_ACTION_POLICY','action_mapping':['NO_E4','LEFT','RIGHT','BOTH'],
        'action_type':'FIXED_TRANSPORT_BASELINES_NOT_TRAINED_POLICY','camera_quality_oracle_used':False})
    write(output/'action_mapping.json',{'schema':'e4_camera_baseline_actions.v1','fixed_evidence':['E0','E1'],
        'optional_primary_available':['E2','E3'],'actions':{'NO_E4':[],'LEFT':['E4_LEFT'],'RIGHT':['E4_RIGHT'],'BOTH':['E4_LEFT','E4_RIGHT']},
        'availability_mask':'Unavailable and deadline-expired optional evidence is not transmitted; E0/E1 exempt from deadline cancellation',
        'trained_ppo_compatible':False})
    write(output/'telemetry_schema.json',{'schema':'multicamera_dl_telemetry.v1','time_basis':'NS3_SIMULATION_ABSOLUTE_MS',
        'fields':{'sim_time_ms':'ms','train_x_m':'m','serving_cell':'integer cell ID','rsrp_trace_value':'raw ns-3 PHY trace value, not relabeled as dBm',
        'sinr_db':'10log10(linear PHY SINR)','handover_active':'boolean','app_queue_payload_bytes':'unsent app payload bytes, not RLC bytes',
        'rolling_evidence_dl_goodput_mbps':'received evidence payload Mbit/s, excludes background and protocol overhead',
        'evidence_rx_payload_bytes':'cumulative unique received evidence payload bytes'},'policy_feature_schema_status':'NOT_FROZEN_FOR_LEARNED_POLICY'})
    write(output/'field_mapping.json',{'direction':'DOWNLINK_REMOTE_HOST_TO_TRAIN_UE','E0':'unchanged frozen compact gzip JSON + original detail sidecar',
        'E1':'unchanged frozen ROI pillar zstd; fixed fallback, not independently selected',
        'E2':'matched primary camera 640px JPEG, clean or synthetic; old SAM3 E2 retained as non-transmitted sidecar',
        'E3':'original standalone H264 only; synthetic rows unavailable; no E2 dependency',
        'E4_LEFT/E4_RIGHT':'versioned additional camera 640px JPEGs; includes explicit missing-sync rows',
        'deadline':'resolved_scenario.json from actual ns-3 mobility state at trigger; verification = control - reader time',
        'control_formula':'trigger + 1000*(distance - (speed*reaction + speed^2/(2*deceleration) + safety_margin))/speed',
        'already_expired_rule':'E0/E1 still transmit; other unsent application fragments canceled',
        'queue':'sender application unsent payload bytes; NOT an RLC/MAC queue',
        'telemetry':'train UE DL PHY measurements; rolling received evidence payload goodput; background load excluded from evidence goodput',
        'packet_cost':'payload bytes plus 16-byte application header per datagram; IP/UDP/GTP/LTE overhead handled by ns-3',
        'transport_scope':'correct lengths and fragment arrival/reassembly; UDP bodies synthetic, not JPEG decoding or receiver display',
        'priority_scope':'application priority and E0-first submission, not a dedicated LTE priority bearer',
        'policy_scope':'fixed baselines; no closed-loop adaptive/PPO claims',
        'safety_scope':'research scenario; draft geometry and pseudo event semantics preserved; not operational alert'})
    readme=ROOT/'ns3_integration/MULTICAMERA_NS3_V1_README.md';remember(readme)
    copy_payload(readme,relative='README.md')
    after={p:fingerprint(Path(p)) for p in before}
    if before!=after:raise ValueError('Source evidence changed during packaging')
    write(output/'source_integrity.json',{'before':before,'after':after,'changed_files':[],'raw_sensor_payload_access':0,'validation_test_payload_access':0})
    write(output/'build_summary.json',{'events':len(events),'event_variant_groups':len(groups),'catalog_rows':len(catalog),
        'availability':dict(Counter(r['availability'] for r in catalog)),'cases_by_stage':dict(Counter(c['stage'] for c in cases)),
        'source_files_unchanged':len(before),'server_ns3_compilation':'NOT_RUN_NS3_NOT_INSTALLED','gpu_used':False})
    files={p.relative_to(output).as_posix():{'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(output.rglob('*')) if p.is_file() and p.name!='.incomplete'}
    write(output/'bundle_manifest.json',{'schema':'multicamera_ns3_bundle.v1','files':files,'events':30,'split':'train',
        'claim':'PORTABLE_RESEARCH_TRANSPORT_BASELINES; NOT PPO OR SAFETY PERFORMANCE',
        'existing_evidence_and_model_files_modified':False,'wireless_direction':'DOWNLINK','time_basis':'NS3_SIMULATION_ABSOLUTE_MS'})
    result=verify(output,allow_incomplete=True);write(output/'validation_report.json',result);(output/'.incomplete').unlink()
    if archive:
        target=output.with_suffix('.tar.gz')
        with target.open('xb') as stream:
            with tarfile.open(fileobj=stream,mode='w:gz') as tar:tar.add(output,arcname=output.name)
        print(json.dumps({'archive':str(target),'bytes':target.stat().st_size,'sha256':digest(target)}))
    print(json.dumps(read(output/'build_summary.json'),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--archive',action='store_true')
    a=p.parse_args();build(a.output,a.archive)
