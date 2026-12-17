from pathlib import Path
import csv
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import build_front_l_e4_refresh_v1 as media
import run_front_l_refresh_ns3_v3 as m
from build_multicamera_ns3_bundle_v1 import DEFAULT_SCENARIO

class RefreshTests(unittest.TestCase):
    def test_only_front_l_modes_and_ids(self):
        self.assertTrue(m.selected('E4','FRONT_L'))
        self.assertFalse(m.selected('E4','NO_E4'))
        for mode in ('LEFT','RIGHT','BOTH'):
            with self.assertRaises(ValueError):m.selected('E4',mode)
        for eid in ('E4_LEFT','E4_RIGHT'):
            with self.assertRaises(ValueError):m.selected(eid,'FRONT_L')

    def test_same_camera_condition_and_no_clean_fallback(self):
        group={'group_id':'g','camera_id':'front_l','camera_condition_id':'front_l/ORIGINAL','variant':'ORIGINAL'}
        rows=[{**group,'evidence_id':eid} for eid in ('E2','E3','E4')]
        m.check_conditions([group],rows)
        for change in ({'camera_id':'front_left'},{'camera_condition_id':'front_l/FROST'},{'variant':'FROST'}):
            with self.assertRaises(ValueError):m.check_conditions([group],rows[:2]+[{**rows[2],**change}])

    def test_primary_binding_is_exact_not_nearest(self):
        row={'frames':{'front_l':'000123','ouster2':'000456'},'raw_timestamps_ns':{'front_l':123456},'sync_frame':'000001'}
        actual=media.bind_primary(row,{'000123':(Path('/tmp/source.png'),123456)})
        self.assertEqual(actual['camera_id'],'front_l')
        self.assertEqual(actual['source_frame'],'000123')
        with self.assertRaises(ValueError):media.bind_primary(row,{'000123':(Path('/tmp/source.png'),123457)})
        with self.assertRaises(ValueError):media.bind_primary(row,{})

    def test_two_second_default_freshness(self):
        case={'group_id':'g','freshness_budget_ms':2000,'scenario':DEFAULT_SCENARIO}
        row={'group_id':'g','message_id':'front1','evidence_id':'E4','version':1,'availability':'READY',
            'payload':{'bytes':2000,'sha256':'a'*64},'ready_offset_from_event_ms':1800,
            'latest_observation_offset_ms':900,'window_end_offset_ms':1000}
        self.assertEqual(m.schedule_rows([row],case)[0]['freshness_expiry_sim_time_ms'],38000)

    def test_one_second_windows_no_duplication(self):
        rows=[{'raw_timestamps_ns':{'front_l':i*100000000+5000*(i%2)}} for i in range(23)]
        windows=media.windows(rows,0,100000000)
        self.assertEqual([len(r['rows']) for r in windows],[10,10,3])
        self.assertEqual(windows[-1]['window_end_offset_ms'],2300)
        self.assertTrue(windows[-1]['partial_tail'])
        self.assertEqual([s for w in windows for s in w['source_slots']],list(range(23)))

    def test_missing_source_slot_and_short_event(self):
        rows=[{'raw_timestamps_ns':{'front_l':i*100000000}} for i in (0,1,3)]
        w=media.windows(rows,0,100000000)[0]
        self.assertEqual(w['missing_slots'],[2])
        self.assertEqual(media.windows(rows[:1],0,100000000)[0]['expected_frames'],1)
        with self.assertRaises(ValueError):media.windows(rows+rows[-1:],0,100000000)

    def test_schedule_freshness_separate_from_verification(self):
        c={'group_id':'g','freshness_budget_ms':1000,'scenario':DEFAULT_SCENARIO}
        row={'group_id':'g','message_id':'left1','evidence_id':'E4','version':1,'availability':'READY',
            'payload':{'bytes':2000,'sha256':'a'*64},'ready_offset_from_event_ms':1100,
            'latest_observation_offset_ms':900,'window_end_offset_ms':1000}
        s=m.schedule_rows([row],c)[0]
        self.assertEqual((s['ready_sim_time_ms'],s['observation_sim_time_ms'],s['freshness_expiry_sim_time_ms']),(36100,35900,37000))
        self.assertEqual(s['priority'],3)
        row.update(availability='TOO_SHORT_FOR_VIDEO',payload=None,ready_offset_from_event_ms=None)
        s=m.schedule_rows([row],c)[0];self.assertEqual(s['payload_bytes'],'');self.assertEqual(s['observation_sim_time_ms'],'')

    def test_readiness_models_are_explicit(self):
        row={'group_id':'g','message_id':'left1','evidence_id':'E4','version':1,'availability':'READY',
            'payload':{'bytes':2000,'sha256':'a'*64},'ready_offset_from_event_ms':1800,
            'ready_models_offset_ms':{'RGB_BUFFER_PROFILE_MEDIAN':1800,'RGB_BUFFER_PROFILE_P95':2200,'OFFLINE_REPLAY_TOTAL':3500},
            'latest_observation_offset_ms':900,'window_end_offset_ms':1000}
        case={'group_id':'g','scenario':DEFAULT_SCENARIO,'freshness_budget_ms':1000,'e4_ready_model':'RGB_BUFFER_PROFILE_P95'}
        self.assertEqual(m.schedule_rows([row],case)[0]['ready_sim_time_ms'],37200)
        case['e4_ready_model']='UNMEASURED_GUESS'
        with self.assertRaises(ValueError):m.schedule_rows([row],case)

    def make_fixture(self,directory):
        config={**DEFAULT_SCENARIO,'train_to_crossing_distance_at_trigger_m':400.}
        case={'scenario':config,'e4_mode':'FRONT_L','freshness_budget_ms':1000}
        v=100/3.6;control=35000+1000*(400-(v+v*v/1.6+25))/v;deadline=control-1500
        m.write(directory/'resolved_scenario.json',{'trigger_sim_time_ms':35000,'control_deadline_sim_time_ms':control,'verification_deadline_sim_time_ms':deadline,
            'train_speed_mps':v,'brake_deceleration_mps2':.8,'reaction_s':1,'safety_margin_m':25,'reader_decision_s':1.5,
            'train_position_at_trigger_m':0,'conflict_point_m':400})
        schedule=[{'message_id':'left1','evidence_id':'E4','version':1,'availability':'READY','mandatory':0,
            'ready_sim_time_ms':36100,'observation_sim_time_ms':35900,'freshness_expiry_sim_time_ms':37000,'payload_bytes':2000}]
        result={'message_id':'left1','evidence_id':'E4','version':1,'availability':'READY','selected':1,
            'ready_sim_time_ms':36100,'verification_deadline_sim_time_ms':deadline,'first_tx_sim_time_ms':36100,
            'last_tx_sim_time_ms':36101,'complete_rx_sim_time_ms':36130,'payload_bytes':2000,'tx_payload_bytes':2000,'rx_payload_bytes':2000,
            'packets_tx':2,'packets_rx':2,'app_header_tx_bytes':32,'status':'DELIVERED','deadline_met':'',
            'observation_sim_time_ms':35900,'freshness_expiry_sim_time_ms':37000,'display_status':'DISPLAYED','cancel_reason':'','freshness_met':1}
        m.write_csv(directory/'network_result.csv',[result],m.RESULT_FIELDS)
        fields=('message_id','evidence_id','version','complete_rx_sim_time_ms','observation_sim_time_ms','freshness_expiry_sim_time_ms','display_status')
        m.write_csv(directory/'refresh_delivery.csv',[{k:result[k] for k in fields}],fields)
        m.write_csv(directory/'downlink_telemetry.csv',[{'sim_time_ms':36135,'app_queue_payload_bytes':0,'rolling_evidence_dl_goodput_mbps':.032,
            'evidence_rx_payload_bytes':2000,'front_l_display_version':1,'front_l_aoi_ms':235,'front_l_update_gap_ms':5}])
        return case,schedule,result

    def test_refresh_allowed_after_initial_event_deadline(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);case,schedule,result=self.make_fixture(directory)
            self.assertEqual(m.validate_result(directory,case,schedule)[0][0]['freshness_met'],'1')

    def test_stale_and_nonfinite_display_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);case,schedule,result=self.make_fixture(directory)
            for changes in ({'complete_rx_sim_time_ms':38000},{'last_tx_sim_time_ms':'nan'}, {'deadline_met':1}, {'packets_rx':1}):
                with (directory/'network_result.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=m.RESULT_FIELDS);w.writeheader();w.writerow({**result,**changes})
                with self.assertRaises(ValueError):m.validate_result(directory,case,schedule)

    def test_missing_receive_log_is_not_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);case,schedule,result=self.make_fixture(directory)
            with (directory/'refresh_delivery.csv').open('w') as f:f.write('message_id,evidence_id\n')
            with self.assertRaises(ValueError):m.validate_result(directory,case,schedule)

    def test_old_multicamera_telemetry_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);case,schedule,result=self.make_fixture(directory)
            with (directory/'downlink_telemetry.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['sim_time_ms','app_queue_payload_bytes','rolling_evidence_dl_goodput_mbps','evidence_rx_payload_bytes','left_aoi_ms'])
                w.writeheader();w.writerow({'sim_time_ms':36135,'app_queue_payload_bytes':0,'rolling_evidence_dl_goodput_mbps':.032,'evidence_rx_payload_bytes':2000,'left_aoi_ms':235})
            with self.assertRaises(ValueError):m.validate_result(directory,case,schedule)

    def test_portable_command_and_modes(self):
        c={'scenario':DEFAULT_SCENARIO,'e4_mode':'FRONT_L','rng_seed':1,'rng_run':1,'background_mbps':20,'pacing_ms':1}
        rows=[{'evidence_id':'E4','availability':'READY','ready_sim_time_ms':40000,'freshness_expiry_sim_time_ms':100000}]
        args=m.arguments(c,Path('/tmp/with space/a.csv'),Path('/tmp/with space'),rows)
        self.assertEqual(args[0],'scratch/lte_railway_front_l_refresh_v3');self.assertIn('--simTime=105.0',args)
        self.assertFalse(m.selected('E4','NO_E4'))

if __name__=='__main__':unittest.main()
