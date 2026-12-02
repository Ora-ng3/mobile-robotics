"""Run the report's actual functions against synthetic maps and fake hardware."""
import ast
import csv
from copy import deepcopy
import heapq
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from ..configuration import ROOT
from ..localization import WheelModel, TimedEstimator, PoseEKF
from ..mission import carried_pose, carried_covariance
from ..segmentation_robot import make_robot_program
from ..thymio_io import RobotFleet


CALIBRATION = np.array([
    [7, 1600, 1730], [6, 1890, 2090], [5, 2250, 2420], [4, 2680, 2900],
    [3, 3315, 3575], [2, 4100, 4280], [1.5, 4360, 4420],
    [1, 4420, 4490], [.5, 4460, 4510],
], float)


def report_scope():
    report = json.loads((ROOT/'segmentation.ipynb').read_text(encoding='utf-8'))
    scope = dict(np=np, cv2=cv2, heapq=heapq, clock=time, threading=threading,
                 csv=csv, deepcopy=deepcopy, PROJECT_DIR=ROOT,
                 WheelModel=WheelModel, TimedEstimator=TimedEstimator,
                 carried_pose=carried_pose, carried_covariance=carried_covariance)
    existing = {'inflated_mask', 'point_is_free', 'segment_is_free', 'astar',
                'pixel_to_world', 'pose_marker_cm'}
    for cell in report['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and (
                'automatic_mission' in cell.get('metadata', {}) or node.name in existing
            ):
                exec(compile(ast.Module(body=[node], type_ignores=[]), 'segmentation.ipynb', 'exec'), scope)
    config = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    scope.update(control_config=config,
        mission_settings=dict(dock_distance_mm=18, dock_alignment_start_mm=40,
            dock_search_target=80, dock_approach_target=40, dock_turn_target=30,
            dock_distance_tolerance_mm=1, dock_alignment_tolerance_mm=2,
            dock_stable_updates=3, dock_timeout_s=20., transfer_speed_mm_s=20.,
            transfer_position_tolerance_mm=8., boarding_confirmation_mm=15.,
            boarding_confirmation_s=.6, transfer_camera_age_s=.7, transfer_timeout_s=40.,
            navigation_timeout_s=180., startup_timeout_s=20., print_period_s=1.),
        models={r: WheelModel.simulation() for r in ('explorer', 'ferry')},
        ROBOT_IDS={'explorer': 4, 'ferry': 5}, MARKERS={'pizzeria': {'id': 6}},
        ROLE_CONFIG={r: dict(marker_forward_mm=0., heading_offset_deg=0.) for r in ('explorer', 'ferry')},
        camera_covariance=np.diag([64., 64., .005]), px_per_cm=1.,
        WORLD_ORIGIN_PX=np.array([0., 119.]), USE_CAMERA=True)
    return scope


class LocalDockingTests(unittest.TestCase):
    def program(self):
        from tdmclient.repl import TDMConsole
        from tdmclient.util import transpiler_events_to_register
        source = make_robot_program(CALIBRATION)
        compiled = TDMConsole.transpile(source)
        events = dict(transpiler_events_to_register(compiled))
        self.assertEqual(events['navdock'], 10)
        self.assertEqual(events['navdockstatus'], 6)
        # Regression: caller and final return must use the SAME temporary slot.
        generated = compiled.get_output()
        sub = generated.split('sub distance_mm', 1)[1].split('onevent ', 1)[0]
        self.assertEqual(sum(line.strip() == 'return' for line in sub.splitlines()), 1)
        self.assertIn('_distance_mm__tmp[0] = _distance_mm_result', sub)
        env = dict(onevent=lambda f: f, timer_period=[0], prox_horizontal=[0]*7,
                   emit=lambda *values: None)
        exec(source, env)
        center = env['button_center']
        env['button_center'] = 0
        env['navresume']()
        env['navdock'](1, 18, 40, 80, 40, 30, 1, 2, 3, 200)
        return env, center

    def test_far_readings_do_not_align_and_success_releases_normal_control(self):
        env, _ = self.program()
        for pair in ((1601, 1732), (1602, 1695), (1582, 1702), (1616, 1740)):
            env['prox_horizontal'][5:7] = pair
            env['prox']()
            self.assertEqual((env['motor_left_target'], env['motor_right_target']), (-80, -80))
            self.assertEqual(env['dock_aligned'], 0)
        env['navcmd'](300, 300)  # PC commands cannot override local docking.
        self.assertEqual(env['motor_left_target'], -80)
        env['prox_horizontal'][5:7] = [3978, 4370]
        env['prox']()
        self.assertEqual((env['motor_left_target'], env['motor_right_target']), (-30, 30))
        for _ in range(3):
            env['prox_horizontal'][5:7] = [4204, 4336]
            env['prox']()
        self.assertEqual(env['dock_stage'], 2)
        env['navcmd'](120, 125)
        env['timer0']()
        self.assertEqual((env['motor_left_target'], env['motor_right_target']), (120, 125))

    def test_centre_timeout_and_communication_loss_stop_locally(self):
        env, center = self.program()
        env['prox']()
        env['button_center'] = 1
        center()
        self.assertEqual(env['motor_left_target'], 0)
        env['navcmd'](300, 300)
        self.assertEqual(env['motor_left_target'], 0)
        env, _ = self.program()
        for _ in range(200):
            env['navcmd'](0, 0)
            env['prox']()
            env['timer0']()
        self.assertEqual(env['dock_stage'], 3)
        self.assertEqual(env['motor_left_target'], 0)
        env, _ = self.program()
        env['prox']()
        for _ in range(20):
            env['timer0']()
        self.assertEqual(env['stopped'], 2)
        self.assertEqual(env['motor_right_target'], 0)

    def test_docking_tokens_and_snapshot_are_isolated(self):
        fleet = RobotFleet({'robots': {'explorer': {}, 'ferry': {}}}, robot_program='custom')
        first = fleet.start_docking('ferry', [18]*9)
        second = fleet.start_docking('ferry', [18]*9)
        self.assertNotEqual(first, second)
        snap = fleet.snapshot()
        snap['ferry']['docking']['stage'] = 99
        self.assertEqual(fleet.snapshot()['ferry']['docking']['stage'], 0)
        fleet.stop()
        self.assertFalse(fleet.dock_requests)


class SegmentationMissionTests(unittest.TestCase):
    def setUp(self):
        self.s = report_scope()

    def scene(self):
        s = self.s
        land = np.zeros((120, 220), np.uint8)
        land[20:100, 10:70] = 255
        land[20:100, 150:210] = 255
        s.update(land_mask=land, land_free=land > 0, passenger_island=0,
                 RADII_CM={'explorer': 1., 'ferry': 1.}, TRANSPORT_RADIUS_CM=1.2,
                 MARGIN_CM=.5, CORNER_EXTRA_CM=1., APPROACH_DISTANCE_CM=20.,
                 width=220, height=120, image_bgr=np.zeros((120, 220, 3), np.uint8))
        s['boxes'] = [dict(island=0, center_px=np.array([40., 60.]),
                          corners_px=np.array([[10, 20], [70, 20], [70, 100], [10, 100]])),
                      dict(island=1, center_px=np.array([180., 60.]),
                          corners_px=np.array([[150, 20], [210, 20], [210, 100], [150, 100]]))]
        s['polygons'] = [box['corners_px'] for box in s['boxes']]
        s['detect_aruco'] = lambda image: {6: np.float32([[175, 55], [185, 55], [185, 65], [175, 65]])}
        s['nodes'] = [dict(xy_px=np.array(p, float), domain=domain) for p, domain in [
            ([40, 60], 'land'), ([180, 60], 'land'), ([90, 60], 'sea'),
            ([130, 60], 'sea'), ([100, 90], 'sea'), ([35, 60], 'land')]]
        s['graph'] = {0: {5: 5.}, 1: {}, 2: {3: 40., 4: 32., 0: 50.},
                      3: {2: 40., 4: 43.}, 4: {2: 32., 3: 43.}, 5: {0: 5.}}
        s.update(land_node_ids=[0, 1], sea_node_ids=[2, 3, 4],
                 passenger_start_id=5, ferry_start_id=4)
        s['boarding'] = [dict(island=0, land_id=0, sea_id=0,
            land_xy_px=np.array([40., 60.]), sea_xy_px=np.array([90., 60.]),
            midpoint_px=np.array([70., 60.]), normal=np.array([1., 0.])),
            dict(island=1, land_id=1, sea_id=1, land_xy_px=np.array([180., 60.]),
            sea_xy_px=np.array([130., 60.]), midpoint_px=np.array([150., 60.]), normal=np.array([-1., 0.]))]
        return s['plan_complete_mission']()

    def filters(self):
        filters = {role: TimedEstimator(95.) for role in ('explorer', 'ferry')}
        for tracker in filters.values():
            tracker.initialize([0., 0., 0.], 10., self.s['camera_covariance'])
        return filters

    def test_complete_plan_includes_loaded_clearance_and_final_island(self):
        plan = self.scene()
        self.assertEqual(plan['pickup']['island'], 0)
        self.assertEqual(plan['landing']['island'], 1)
        self.assertEqual(plan['pizza_island'], 1)
        np.testing.assert_array_equal(plan['paths_px']['final_walk'][-1], [180, 60])
        for a, b in zip(plan['paths_px']['transport'][:-1], plan['paths_px']['transport'][1:]):
            self.assertTrue(self.s['segment_is_free'](a, b, plan['loaded_free']))
        self.assertGreaterEqual(plan['loaded_radius_cm'], 2.5)

    def test_reverse_follower_and_final_heading_latch(self):
        s = self.s
        s['WORLD_ORIGIN_PX'] = np.zeros(2)
        reverse = s['make_path']([[-10., 0.]], heading=0., reverse=True, transfer=True)
        command = s['follow_path'](reverse, np.zeros(3), s['models']['explorer'])
        self.assertLess(command[0], 0)
        self.assertLess(command[1], 0)
        follower = s['make_path']([[0., 0.]], heading=np.pi/2)
        s['follow_path'](follower, np.zeros(3), s['models']['ferry'])
        self.assertTrue(follower['at_goal'])
        s['follow_path'](follower, np.array([15., 0., np.pi/2]), s['models']['ferry'])
        self.assertTrue(follower['done'])

    def test_cargo_frame_and_camera_handover(self):
        s = self.s
        base = np.array([300., 400., 2.1])
        offset = np.array([35., 4., -.07])
        passenger = carried_pose(base, offset)
        np.testing.assert_allclose(s['relative_pose'](base, passenger), offset, atol=1e-10)
        np.testing.assert_allclose(s['ferry_pose_from_passenger'](passenger, offset), base, atol=1e-10)
        covariance = s['ferry_covariance_from_passenger'](passenger, offset)
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0))
        filters = self.filters()
        filters['ferry'].initialize(base, 10., s['camera_covariance'])
        telemetry = {r: dict(targets=(0, 0)) for r in filters}
        mission = dict(state='TRANSPORT', carried_offset=offset)
        s['update_live_estimates'](filters, telemetry, {'explorer': passenger}, 10.1, 10.2, mission)
        np.testing.assert_allclose(filters['ferry'].ekf.x, base, atol=1e-8)
        self.assertEqual(mission['ferry_camera_source'], 'passenger marker')
        self.assertGreater(filters['ferry'].last_camera, 10.)
        # During unboarding the passenger must NOT drag the ferry estimate.
        mission.update(state='UNBOARDING', carried_offset=None)
        previous = filters['ferry'].ekf.x.copy()
        s['update_live_estimates'](filters, telemetry, {'explorer': passenger+[10., 0., 0.]}, 10.3, 10.4, mission)
        np.testing.assert_allclose(filters['ferry'].ekf.x, previous, atol=1e-8)

    def test_loaded_follower_converges_without_spinning_at_the_endpoint(self):
        s = self.s
        s['WORLD_ORIGIN_PX'] = np.zeros(2)
        follower = s['make_path']([[0., 0.], [20., -15.], [40., -15.]], heading=2.6)
        model = s['models']['ferry']
        truth = PoseEKF(model.wheelbase_mm, [0., 0., 0.])
        offset = np.array([35., 4., -.07])
        for step in range(2000):
            passenger_camera = carried_pose(truth.x, offset)
            ferry_camera = s['ferry_pose_from_passenger'](passenger_camera, offset)
            commands = s['follow_path'](follower, ferry_camera, model)
            truth.predict(model.speed('left', commands[0]), model.speed('right', commands[1]), .05)
            if follower['done']:
                break
        self.assertTrue(follower['done'], 'Loaded ferry never completed its terminal heading')
        self.assertLess(step, 1000)
        self.assertLess(np.linalg.norm(truth.x[:2]-follower['points'][-1]), 15.)
        self.assertLess(abs(s['wrap_angle'](truth.x[2]-2.6)), np.deg2rad(10.))

    def test_either_centre_button_aborts_the_whole_mission(self):
        s = self.s
        filters = self.filters()
        for role in filters:
            telemetry = {r: dict(targets=(0, 0), time=10., stop=int(r == role)) for r in filters}
            message = s['live_safety_error'](SimpleNamespace(connected=True), telemetry,
                                           filters, {'state': 'TRANSPORT'}, 10.)
            self.assertIn(role, message)

    def test_all_transfers_are_automatic_and_stale_dock_token_is_ignored(self):
        s = self.s
        plan = self.scene()
        filters = self.filters()
        fleet = MagicMock()
        fleet.start_docking.side_effect = [1, 2]
        mission = dict(state='CONNECTING', plan=plan, carried_offset=None, followers={})
        raw, seen = {}, {'explorer': 10., 'ferry': 10.}
        telemetry = {'ferry': {'docking': {'token': 0, 'stage': 0}}}
        s['enter_phase'](mission, 'RENDEZVOUS', filters, fleet, 10.)
        # Finish the two independent rendezvous followers.
        for role, follower in mission['followers'].items():
            follower['index'] = len(follower['points'])-1
            filters[role].ekf.x = np.r_[follower['points'][-1], follower['heading']]
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 10.1)
        self.assertEqual(mission['state'], 'DOCK_PICKUP')
        telemetry['ferry']['docking'] = dict(token=1, stage=2)
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 10.2)
        self.assertEqual(mission['state'], 'BOARDING')
        target = mission['boarding_target']
        # A passenger still on land cannot be skipped by a key or token.
        raw['explorer'] = np.r_[target+[100., 0.], mission['boarding_anchor'][2]]
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 10.3)
        self.assertEqual(mission['state'], 'BOARDING')
        raw['explorer'] = np.r_[target, mission['boarding_anchor'][2]]
        filters['explorer'].ekf.x = raw['explorer'].copy()
        seen['explorer'] = 10.4
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 10.4)
        # A reused camera sample cannot satisfy the hold duration.
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 11.)
        self.assertEqual(mission['state'], 'BOARDING')
        seen['explorer'] = 11.1
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 11.1)
        self.assertEqual(mission['state'], 'TRANSPORT')
        follower = mission['followers']['ferry']
        filters['ferry'].ekf.x = np.r_[follower['points'][-1], follower['heading']]
        # Advance the path index as the real robot would through its corners.
        follower['index'] = len(follower['points'])-1
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 11.2)
        self.assertEqual(mission['state'], 'DOCK_DROPOFF')
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 11.3)
        self.assertEqual(mission['state'], 'DOCK_DROPOFF')
        telemetry['ferry']['docking'] = dict(token=2, stage=2)
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 11.4)
        self.assertEqual(mission['state'], 'UNBOARDING')
        self.assertIsNone(mission['carried_offset'])
        follower = mission['followers']['explorer']
        self.assertTrue(follower['reverse'])
        raw['explorer'] = np.r_[follower['points'][-1], follower['heading']]
        filters['explorer'].ekf.x = raw['explorer'].copy()
        seen['explorer'] = 11.5
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 11.5)
        self.assertEqual(mission['state'], 'FINAL_WALK')
        follower = mission['followers']['explorer']
        filters['explorer'].ekf.x = np.r_[follower['points'][-1], 0.]
        s['mission_step'](mission, filters, fleet, telemetry, raw, seen, 11.6)
        self.assertEqual(mission['state'], 'DONE')

    def test_stale_passenger_pauses_boarding_and_timeout_does_not_skip(self):
        s = self.s
        plan = self.scene()
        filters = self.filters()
        mission = dict(state='BOARDING', plan=plan, entered=10., followers={},
                       board_valid_since=10.)
        command = s['mission_step'](mission, filters, MagicMock(), {}, {}, {'explorer': 8.}, 11.)
        self.assertEqual(command, {'explorer': (0, 0), 'ferry': (0, 0)})
        with self.assertRaisesRegex(RuntimeError, 'timed out'):
            s['mission_step'](mission, filters, MagicMock(), {}, {}, {'explorer': 8.}, 60.)
        self.assertEqual(mission['state'], 'BOARDING')

    def test_runtime_auto_starts_and_interrupt_always_stops_and_closes(self):
        s = self.s
        plan = self.scene()
        s.update(complete_plan=plan, mission_robot_program='not executed')
        s['mission_settings']['startup_timeout_s'] = 100.
        start_poses = {role: np.r_[s['pixel_to_world'](plan['paths_px'][role+'_pickup'][0]), 0.]
                       for role in ('explorer', 'ferry')}

        class FakeFleet:
            def __init__(self, *args, **kwargs):
                self.connected = True
                self.message = 'connected'
                self.lock = threading.Lock()
                self.resume_requested = False
                self.closed = self.stopped = False
                self.commands = []

            def connect(self):
                pass

            def snapshot(self):
                return {r: dict(targets=(0, 0), time=time.monotonic(),
                                stop=0 if self.resume_requested else 1,
                                docking=dict(token=0, stage=0)) for r in start_poses}

            def command(self, value):
                self.commands.append(value)

            def stop(self):
                self.stopped = True

            def close(self):
                self.closed = True

        fleet = FakeFleet()
        s['RobotFleet'] = lambda *a, **kw: fleet

        class FakeCameraThread:
            ident = 1

            def __init__(self, target, args, **kwargs):
                self.shared = args[0]

            def start(self):
                self.shared.update(observations=start_poses, captured=time.monotonic())

            def join(self, timeout):
                pass

        entered = []
        original = s['enter_phase']

        def remember(*args):
            entered.append(args[1])
            return original(*args)

        s['enter_phase'] = remember
        s['save_live_log'] = MagicMock()
        s['draw_live_mission'] = lambda image, *args: image
        with patch.object(threading, 'Thread', FakeCameraThread), \
             patch.object(cv2, 'namedWindow'), patch.object(cv2, 'resizeWindow'), \
             patch.object(cv2, 'imshow'), patch.object(cv2, 'destroyAllWindows'), \
             patch.object(cv2, 'getWindowProperty', return_value=1), \
             patch.object(cv2, 'waitKey', side_effect=[255, KeyboardInterrupt()]):
            mission, _ = s['run_complete_project'](plan)
        self.assertIn('RENDEZVOUS', entered)  # No s/b/d key was supplied.
        self.assertEqual(mission['state'], 'STOPPED')
        self.assertTrue(fleet.stopped and fleet.closed)


if __name__ == '__main__':
    unittest.main()
