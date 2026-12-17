#!/usr/bin/env python3
"""Export measured transport inputs, not media, for git-clone-and-run ns-3 experiments."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil

import run_front_l_refresh_ns3_v3 as runner
from run_front_l_local_v4 import PACKAGE_SCHEMA, sha256, verify_package, write

ROOT=Path(__file__).resolve().parents[1]
INPUTS=('event_groups.jsonl','evidence_catalog.jsonl','experiment_matrix.jsonl',
        'readiness_contract.json','refresh_transport_contract.json','metrics_contract.json',
        'model_registry.json','e4_contract.json','encoder_benchmark.json')


def inventory(root):
    return {p.relative_to(root).as_posix():{'bytes':p.stat().st_size,'sha256':sha256(p)}
            for p in sorted(root.rglob('*')) if p.is_file() and p.name!='.incomplete'}


def copy_new(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with source.open('rb') as inp,target.open('xb') as out:shutil.copyfileobj(inp,out)


def build(source,output,root=ROOT):
    source=source.resolve(strict=True);output=output.resolve()
    if output.exists():raise FileExistsError('Use a NEW Git bundle directory')
    if output==source or source in output.parents or output in source.parents:raise ValueError('Separate output required')
    source_validation=runner.verify(source)
    frozen=runner.read(source/'bundle_manifest.json')
    if frozen['schema']!='front_l_refresh_ns3_bundle.v3':raise ValueError('Full source with materialized media required')
    before=inventory(source)
    output.mkdir(parents=True);(output/'.incomplete').touch(exist_ok=False)
    bundle=output/'bundle';bundle.mkdir()
    for rel in INPUTS+('ns3/lte_railway_front_l_refresh_v3.cc','ns3/front_l_refresh_core_v3.h'):
        copy_new(source/rel,bundle/rel)
    copy_new(source/'bundle_manifest.json',bundle/'source_bundle_manifest.json')
    for name in ('run_front_l_refresh_ns3_v3.py','run_multicamera_ns3_v1.py'):
        copy_new(root/'tools'/name,bundle/name)
    copy_new(root/'tools/run_front_l_local_v4.py',output/'run_local.py')
    copy_new(root/'ns3_integration/FRONT_L_GIT_BUNDLE_V1_README.md',output/'README.md')
    catalog=runner.lines(source/'evidence_catalog.jsonl')
    write(bundle/'export_receipt.json',{'schema':'front_l_schedule_export.v1',
        'status':'PASS_FULL_SOURCE_HASHES_AT_EXPORT_NOT_NS3_EXECUTION',
        'source_bundle_manifest_sha256':sha256(source/'bundle_manifest.json'),
        'source_validation':source_validation,
        'available_payload_entries':sum(r['availability']=='READY' for r in catalog),
        'payload_files_copied':0,'raw_source_payload_access':0,
        'claim':'Actual bytes and timing from already generated train evidence; no dummy media, no media decoding'})
    write(bundle/'bundle_manifest.json',{'schema':'front_l_refresh_ns3_schedule.v1',
        'payload_files_included':False,'source_manifest_path':'source_bundle_manifest.json',
        'source_bundle_manifest_sha256':sha256(source/'bundle_manifest.json'),
        'files':inventory(bundle),'baseline_only':True,'source_split':'train',
        'wireless_direction':'DOWNLINK','time_basis':'NS3_SIMULATION_ABSOLUTE_MS'})
    write(output/'package_manifest.json',{'schema':PACKAGE_SCHEMA,'bundle_directory':'bundle',
        'bundle_manifest_sha256':sha256(bundle/'bundle_manifest.json'),'files':inventory(output),
        'target_version':'3.47','payload_materialization':'OMITTED_FOR_BYTE_COUNT_SIMULATION',
        'ns3_execution_status':'NOT_EXECUTED_ON_SERVER'})
    (output/'.incomplete').unlink()
    _,_,validation=verify_package(output)
    # Both versions must feed exactly the same schedule and C++ arguments (apart from paths).
    original=runner.lines(source/'evidence_catalog.jsonl');exported=runner.lines(bundle/'evidence_catalog.jsonl')
    cases=runner.lines(bundle/'experiment_matrix.jsonl')
    for case in cases:
        if runner.schedule_rows(original,case)!=runner.schedule_rows(exported,case):raise ValueError('Export changed simulation schedule')
    if inventory(source)!=before:raise ValueError('Source changed during export')
    files=inventory(output)
    return {'status':'PASS_GIT_BYTE_COUNT_BUNDLE_NOT_NS3_EXECUTION','files':len(files),
            'total_bytes':sum(f['bytes'] for f in files.values()),'source_files_changed':0,
            'identical_schedule_cases':len(cases),'verification':validation}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-bundle',type=Path,default=ROOT/'outputs/communication/ns3_front_l_e4_refresh_bundle_v3')
    p.add_argument('--output',type=Path,default=ROOT/'communication_bundles/front_l_ns3_v1')
    a=p.parse_args();print(json.dumps(build(a.source_bundle,a.output),ensure_ascii=False,indent=2))
