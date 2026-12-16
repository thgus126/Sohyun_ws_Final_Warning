import csv
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import run_multicamera_ns3_v1 as m
from build_multicamera_ns3_bundle_v1 import DEFAULT_SCENARIO


class MulticameraNs3Tests(unittest.TestCase):
    def test_absolute_mapping_and_missing(self):
        case={'group_id':'g','scenario':DEFAULT_SCENARIO}
        data=[{'group_id':'g','message_id':'a','evidence_id':'E0','version':1,'availability':'READY','ready_offset_from_event_ms':125.,'payload':{'bytes':100,'sha256':'a'*64}},
              {'group_id':'g','message_id':'b','evidence_id':'E4_RIGHT','version':2,'availability':'MISSING_SYNC','ready_offset_from_event_ms':None,'payload':None}]
        rows=m.schedule_rows(data,case)
        self.assertEqual(rows[0]['ready_sim_time_ms'],35125.)
        self.assertEqual(rows[1]['ready_sim_time_ms'],'')
        self.assertEqual(rows[1]['payload_bytes'],'')
        self.assertEqual(rows[0]['mandatory'],1)

    def test_selection_does_not_use_camera_ground_truth(self):
        for mode in m.MODES:
            self.assertTrue(m.selected('E0',mode));self.assertTrue(m.selected('E1',mode))
        self.assertFalse(m.selected('E4_LEFT','RIGHT'))
        self.assertTrue(m.selected('E4_RIGHT','RIGHT'))
        self.assertFalse(m.selected('E4_RIGHT','NO_E4'))

    def test_command_paths_and_no_double_offset(self):
        case={'scenario':DEFAULT_SCENARIO,'e4_mode':'LEFT','rng_seed':1,'rng_run':2,'background_mbps':20,'pacing_ms':1}
        args=m.arguments(case,Path('/tmp/space in path/schedule.csv'),Path('/tmp/space in path'),[{'availability':'READY','ready_sim_time_ms':85000}])
        self.assertIn('--simTime=90.0',args)
        self.assertFalse(any('traceTimeOffset' in a for a in args))
        self.assertIn('--scheduleCsv=/tmp/space in path/schedule.csv',args)

    def test_reject_nonfinite_and_path_escape(self):
        for value in ('nan','inf','-inf'):
            with self.assertRaises(ValueError):m.finite(value)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'child').mkdir();(root/'outside').write_text('test')
            with self.assertRaises(ValueError):m.inside(root/'child','../outside')

    def make_result_fixture(self,root):
        case={'scenario':DEFAULT_SCENARIO,'e4_mode':'NO_E4'}
        expected=[{'message_id':'g-E0-v001','evidence_id':'E0','version':1,'availability':'READY','ready_sim_time_ms':35100.,'payload_bytes':100}]
        scenario={'trigger_sim_time_ms':35000.,'verification_deadline_sim_time_ms':50238.888888889,
            'control_deadline_sim_time_ms':51738.888888889,'train_speed_mps':100/3.6,'brake_deceleration_mps2':.8,
            'reaction_s':1.,'safety_margin_m':25.,'reader_decision_s':1.5,'train_position_at_trigger_m':0.,'conflict_point_m':1000.}
        result={'message_id':'g-E0-v001','evidence_id':'E0','version':1,'availability':'READY','selected':1,
            'ready_sim_time_ms':35100.,'verification_deadline_sim_time_ms':scenario['verification_deadline_sim_time_ms'],
            'first_tx_sim_time_ms':35100.,'last_tx_sim_time_ms':35100.,'complete_rx_sim_time_ms':35120.,
            'payload_bytes':100,'tx_payload_bytes':100,'rx_payload_bytes':100,'packets_tx':1,'packets_rx':1,
            'app_header_tx_bytes':16,'status':'DELIVERED','deadline_met':1}
        m.write(root/'resolved_scenario.json',scenario)
        m.write_csv(root/'network_result.csv',[result],m.RESULT_FIELDS)
        m.write_csv(root/'downlink_telemetry.csv',[{'sim_time_ms':35000,'app_queue_payload_bytes':0,'rolling_evidence_dl_goodput_mbps':0,'evidence_rx_payload_bytes':0}])
        return case,expected,result

    def test_valid_transport_fixture_and_false_completion_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case,expected,result=self.make_result_fixture(root)
            self.assertEqual(len(m.validate_result(root,case,expected)[0]),1)
            result['rx_payload_bytes']=99
            with (root/'network_result.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=m.RESULT_FIELDS);w.writeheader();w.writerow(result)
            with self.assertRaises(ValueError):m.validate_result(root,case,expected)

    def test_missing_or_duplicate_result_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case,expected,result=self.make_result_fixture(root)
            with (root/'network_result.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=m.RESULT_FIELDS);w.writeheader();w.writerows([result,result])
            with self.assertRaises(ValueError):m.validate_result(root,case,expected)

    def test_nonfinite_receive_and_late_optional_send_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case,expected,result=self.make_result_fixture(root)
            for change in ({'last_tx_sim_time_ms':'nan'}, {'evidence_id':'E2','first_tx_sim_time_ms':60000.,'last_tx_sim_time_ms':60000.,'complete_rx_sim_time_ms':60010.,'deadline_met':0}):
                altered={**result,**change}
                expected[0]['evidence_id']=altered['evidence_id']
                with (root/'network_result.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=m.RESULT_FIELDS);w.writeheader();w.writerow(altered)
                with self.assertRaises(ValueError):m.validate_result(root,case,expected)

    def test_expired_deadline_does_not_cancel_mandatory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case,expected,result=self.make_result_fixture(root)
            result.update(first_tx_sim_time_ms=60000.,last_tx_sim_time_ms=60000.,complete_rx_sim_time_ms=60010.,deadline_met=0)
            with (root/'network_result.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=m.RESULT_FIELDS);w.writeheader();w.writerow(result)
            self.assertEqual(m.validate_result(root,case,expected)[0][0]['deadline_met'],'0')

    def test_incomplete_bundle_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.incomplete').touch()
            with self.assertRaises(ValueError):m.verify(root)


if __name__=='__main__':unittest.main()
