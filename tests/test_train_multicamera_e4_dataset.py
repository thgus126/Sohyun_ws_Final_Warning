"""Small invariant tests; all writes use temporary test directories."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import build_train_multicamera_e4_dataset as m


class MulticameraTests(unittest.TestCase):
    def test_seed_repeatable_distinct(self):
        self.assertEqual(m.seed_for('0807_1','front_l'), m.seed_for('0807_1','front_l'))
        self.assertNotEqual(m.seed_for('0807_1','front_l'),m.seed_for('0807_1','front_left'))

    def test_nearest_binding_preserves_anchor(self):
        cameras=m.CAMERAS
        anchor={'frames':{'front_l':'000001','ouster2':'000010'},'raw_timestamps_ns':{'front_l':1000,'ouster2':1100}}
        indexes={c:{'000001':(Path('/not-opened.png'),1000),'000002':(Path('/not-opened2.png'),3000)} for c in cameras}
        multi={'applied_offsets_ns':{c:100 for c in cameras},'offset_estimates':{c:{'method':'auto_nearest_phase_median'} for c in cameras},'slop_ns':100}
        row=m.bind_views('train',anchor,multi,{},indexes)
        self.assertEqual(row['multi_sync_frame'],None)
        self.assertTrue(all(v['source_frame']=='000001' for v in row['views']))
        multi['applied_offsets_ns']['front_left']=1000
        partial=m.bind_views('train',anchor,multi,{},indexes)
        self.assertEqual(partial['views'][1]['source_status'],'MISSING_SYNC')
        self.assertIsNone(partial['views'][1]['source_path'])
        self.assertEqual(partial['camera_span_available_count'],2)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):m.build(Path(tmp))

    def test_valid_partial_review_and_reject_bad_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sample={'sample_id':'0807_1_000001','stress_eligible':False}
            protocol=m.protocol_for([sample],m.VARIANTS)
            m.exclusive_write_json(root/'reader_protocol.json',protocol)
            row={'row_id':protocol['row_ids'][0],'decision':'ACCEPTED','review_profile':'wire_640_q60',
                 'views':{c:{'condition':'UNCERTAIN','visibility':'UNCERTAIN'} for c in m.CAMERAS},'additional_information':'UNCERTAIN'}
            data={'schema':'e4_multicamera_reader_responses.v1','protocol_sha256':protocol['protocol_sha256'],'reviewer':'TEST','rows':[row]}
            m.exclusive_write_json(root/'input.json',data)
            m.import_review(root,root/'input.json',root/'accepted')
            self.assertEqual(m.read_json(root/'accepted/review_summary.json')['accepted_rows'],1)
            data['rows']=[row,row]
            m.exclusive_write_json(root/'duplicate.json',data)
            with self.assertRaises(ValueError):m.import_review(root,root/'duplicate.json',root/'rejected')
            self.assertFalse((root/'rejected').exists())
            data['rows']=[dict(row, review_profile='review_1280')]
            m.exclusive_write_json(root/'wrong_profile.json',data)
            with self.assertRaises(ValueError):m.import_review(root,root/'wrong_profile.json',root/'rejected2')

    def test_short_sample_protocol_has_no_duplicate_rows(self):
        p=m.protocol_for([{'sample_id':'one','stress_eligible':False},{'sample_id':'two','stress_eligible':True}],m.VARIANTS)
        self.assertEqual(len(p['row_ids']),5)
        self.assertEqual(len(set(p['row_ids'])),5)


if __name__=='__main__':unittest.main()
