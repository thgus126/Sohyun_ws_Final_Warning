"""Synthetic metadata fixtures only; these tests do not produce ns-3 measurements."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import run_front_l_refresh_ns3_v3 as r
from build_front_l_git_bundle_v1 import inventory


class ScheduleOnlyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='front_l_git_fixture_')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.full=self.root/'full';self.light=self.root/'light'
        self.full.mkdir();self.light.mkdir()
        group={'group_id':'g','variant':'ORIGINAL','camera_id':'front_l','camera_condition_id':'front_l/ORIGINAL'}
        self.rows=[]
        for i,eid in enumerate(('E0','E1','E2','E3','E4')):
            path=self.full/'payloads'/eid;path.parent.mkdir(exist_ok=True)
            path.write_bytes(b'fixture-not-real-media'+eid.encode())
            self.rows.append({**group,'message_id':eid,'evidence_id':eid,'version':1,'split':'train',
                'codec_dependencies':[],'availability':'READY','ready_offset_from_event_ms':2000,
                'latest_observation_offset_ms':900,'window_end_offset_ms':1000,
                'payload':{'path':f'payloads/{eid}','bytes':path.stat().st_size,'sha256':r.digest(path)}})
        self.case={'case_id':'fixture','group_id':'g','e4_mode':'FRONT_L','freshness_budget_ms':2000,
                   'scenario':{'trigger_sim_time_ms':35000}}
        r.write_lines(self.full/'event_groups.jsonl',[group]);r.write_lines(self.full/'evidence_catalog.jsonl',self.rows)
        r.write_lines(self.full/'experiment_matrix.jsonl',[self.case])
        (self.full/'ns3').mkdir()
        for name in r.SOURCES:(self.full/'ns3'/name).write_text('fixture-source')
        r.write(self.full/'bundle_manifest.json',{'schema':'front_l_refresh_ns3_bundle.v3','files':inventory(self.full)})
        self.source=r.read(self.full/'bundle_manifest.json')
        for rel in ('event_groups.jsonl','evidence_catalog.jsonl','experiment_matrix.jsonl',
                    *('ns3/'+name for name in r.SOURCES)):
            target=self.light/rel;target.parent.mkdir(exist_ok=True)
            shutil.copyfile(self.full/rel,target)
        shutil.copyfile(self.full/'bundle_manifest.json',self.light/'source_bundle_manifest.json')
        self.manifest={'schema':'front_l_refresh_ns3_schedule.v1','payload_files_included':False,
                       'source_manifest_path':'source_bundle_manifest.json',
                       'source_bundle_manifest_sha256':r.digest(self.full/'bundle_manifest.json'),'files':inventory(self.light)}
        r.write(self.light/'bundle_manifest.json',self.manifest)

    def rewrite_manifest(self):
        # Deliberately rebind only the light package hashes, not the frozen source manifest.
        files=inventory(self.light);files.pop('bundle_manifest.json',None)
        self.manifest['files']=files
        (self.light/'bundle_manifest.json').write_text(json.dumps(self.manifest))

    def test_light_validates_references_not_missing_files(self):
        result=r.verify(self.light)
        self.assertEqual(result['payload_files_checked'],0)
        self.assertEqual(result['measured_payload_references_checked'],5)
        self.assertFalse((self.light/'payloads').exists())

    def test_full_still_requires_real_payload(self):
        self.assertEqual(r.verify(self.full)['status'],'PASS')
        (self.full/'payloads/E0').unlink()
        with self.assertRaises(FileNotFoundError):r.verify(self.full)

    def test_schedule_identical(self):
        self.assertEqual(r.schedule_rows(r.lines(self.full/'evidence_catalog.jsonl'),self.case),
                         r.schedule_rows(r.lines(self.light/'evidence_catalog.jsonl'),self.case))

    def test_light_contract_cannot_silently_use_full_schema(self):
        self.manifest['schema']='front_l_refresh_ns3_bundle.v3';self.rewrite_manifest()
        with self.assertRaises(FileNotFoundError):r.verify(self.light)

    def test_explicit_payload_omission_required(self):
        self.manifest.pop('payload_files_included');self.rewrite_manifest()
        with self.assertRaisesRegex(ValueError,'explicitly omit'):r.verify(self.light)

    def test_catalog_changes_rejected_even_if_local_hash_updated(self):
        path=self.light/'evidence_catalog.jsonl';rows=r.lines(path)
        rows[0]['ready_offset_from_event_ms']=123456
        path.write_text(''.join(json.dumps(v)+'\n' for v in rows));self.rewrite_manifest()
        with self.assertRaisesRegex(ValueError,'differs from measured'):r.verify(self.light)

    def test_transport_changes_rejected(self):
        (self.light/'ns3'/r.SOURCES[0]).write_text('changed transport')
        self.rewrite_manifest()
        with self.assertRaisesRegex(ValueError,'differs from measured'):r.verify(self.light)

    def test_source_manifest_binding_rejected(self):
        self.manifest['source_bundle_manifest_sha256']='0'*64;self.rewrite_manifest()
        with self.assertRaisesRegex(ValueError,'Source manifest binding'):r.verify(self.light)

    def test_wrong_bytes_hash_and_missing_reference_rejected(self):
        for change in ({'bytes':999},{'sha256':'0'*64},{'path':'payloads/missing'}):
            row=copy.deepcopy(self.rows[0]);row['payload'].update(change)
            with self.assertRaises(ValueError):r.verify_payload_reference(row,self.source)


if __name__=='__main__':unittest.main()
