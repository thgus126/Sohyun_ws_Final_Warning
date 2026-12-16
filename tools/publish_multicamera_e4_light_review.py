#!/usr/bin/env python3
"""Compact review UI: embeds wire JPEGs; references larger previews relatively."""
import argparse
import base64
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file
from build_train_multicamera_e4_dataset import jsonl, read_json


def publish(dataset,output):
    dataset=dataset.resolve(strict=True)
    output=output.resolve()
    if output.exists():raise FileExistsError(output)
    if (dataset/'.incomplete').exists():raise ValueError('Incomplete dataset')
    rows=jsonl(dataset/'samples.jsonl')
    assets=jsonl(dataset/'assets.jsonl')
    by_id={a['asset_id']:a for a in assets}
    media={}
    for a in assets:
        if a['wire'] is None:continue
        media[a['asset_id']]={
            'wire':'data:image/jpeg;base64,'+base64.b64encode((dataset/a['wire']['path']).read_bytes()).decode(),
            'review':os.path.relpath(dataset/a['review']['path'],output)}
    display=[]
    for r in rows:
        display.append({'row_id':r['row_id'],'sample_id':r['sample_id'],'variant':r['variant'],
            'event_id':r['event_id'],'pseudo_classes':r['anchor_pseudo_classes_not_gt'],
            'views':[{'camera':c,'asset_id':aid,'bytes':by_id[aid]['wire']['bytes'] if by_id[aid]['wire'] else None,
                      'source_status':by_id[aid]['source']['source_status']} for c,aid in r['view_asset_ids'].items()]})
    protocol=read_json(dataset/'reader_protocol.json')
    template=dataset/'code_snapshot/train_multicamera_e4_review.html'
    page=template.read_text().replace('__DATA__',json.dumps({'rows':display,'media':media,'protocol':protocol},ensure_ascii=False).replace('<','\\u003c'))
    page=page.replace('</style>','.controls>label{min-width:0;max-width:100%}.controls input{max-width:100%}.controls select{max-width:100%}.form label{overflow-wrap:anywhere}</style>',1)
    page=page.replace('<h1>E4 추가 카메라 · 원본 / 합성 열화 비교</h1>',
        '<h1>E4 추가 카메라 · 원본 / 합성 열화 비교</h1><p class="muted">경량 검토판: 640px 사진은 HTML에 내장되어 있습니다. 1280px 참고 사진도 보려면 데이터 폴더 전체를 함께 보관하세요.</p>',1)
    output.mkdir(parents=True,exist_ok=False)
    exclusive_write_bytes(output/'index.html',page.encode())
    exclusive_write_json(output/'review_manifest.json',{'schema':'e4_multicamera_light_review.v1',
        'dataset_manifest_sha256':sha256_file(dataset/'dataset_manifest.json'),
        'reader_protocol_sha256':protocol['protocol_sha256'],'review_rows':len(rows),
        'wire_images_embedded':len(media),'reference_images':'RELATIVE_PATHS_IN_PARENT_DATASET',
        'all_sensor_and_evidence_payloads_unchanged':True,'index_bytes':(output/'index.html').stat().st_size,
        'source_template_sha256':sha256_file(template),'publisher_sha256':sha256_file(__file__),
        'presentation_only_change':'compact embedding and narrow-screen form layout'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();publish(a.dataset,a.output)
