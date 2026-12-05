"""Self-contained offline checks. No camera or robot connection is opened."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from main import load_config, prepare_scene, Mission
from navigation import camera, map as terrain_map, path_planning, ekf, movement
from navigation.robot_connection import RobotFleet, robot_assignments
from navigation.thymio_codes import make_robot_program, docking_parameters


def camera_geometry():
    K = np.array([[1000., 0., 640.], [0., 1000., 480.], [0., 0., 1.]])
    tilt, _ = cv2.Rodrigues(np.array([.25, -.1, .06]))
    rotation = tilt @ np.diag([1., -1., -1.])
    camera = np.array([10., 15., 120.])
    translation = -rotation @ camera
    normal = rotation[:, 2]
    plane = dict(K=K, normal=normal, distance_cm=float(normal @ translation))
    table_to_image = K @ np.column_stack([rotation[:, 0], rotation[:, 1], translation])
    return K, rotation, translation, plane, table_to_image

def project(points, K, rotation, translation):
    camera_points = np.asarray(points) @ rotation.T + translation
    pixels = camera_points @ K.T
    return pixels[:, :2]/pixels[:, 2:]

class VisionAndPlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(camera='amaury')
        cls.calibration = camera.CameraCalibration(ROOT/cls.config['camera']['profiles']['amaury']['calibration'])
        cls.image = cls.calibration.undistort(cv2.imread(str(ROOT/cls.config['camera']['recorded_image'])))
        cls.geometry, cls.network, cls.plan, cls.top = prepare_scene(cls.image, cls.calibration, cls.config)

    def test_processing_steps_return_data_without_display_or_hardware(self):
        with patch.object(cv2, 'imshow', side_effect=AssertionError('Unexpected window')), \
             patch.object(cv2, 'VideoCapture', side_effect=AssertionError('Unexpected hardware')):
            markers = camera.detect_markers(self.image)
            self.assertIn(self.config['markers']['ferry']['id'], markers)
            segmentation = terrain_map.segment_land(self.top, markers, self.geometry, self.config['segmentation'])
            self.assertEqual(segmentation['land_mask'].shape, self.top.shape[:2])
            colour = terrain_map.sample_colour(self.top, [self.top.shape[1]//2, self.top.shape[0]//2])
            self.assertEqual(colour.shape, (3,))

    def test_square_union_and_shared_sea_graph_produce_complete_route(self):
        self.assertGreaterEqual(len(self.network.terrain.boxes), 4)
        self.assertNotEqual(self.plan['pickup']['island'], self.plan['landing']['island'])
        self.assertEqual(set(self.plan['paths_px']), {'explorer_pickup', 'ferry_pickup', 'transport', 'final_walk'})
        for key in ('ferry_pickup', 'transport'):
            path = self.plan['paths_px'][key]
            for a, b in zip(path, path[1:]):
                self.assertTrue(terrain_map.segment_is_free(a, b, self.network.terrain.sea_free))
        self.assertAlmostEqual(self.plan['cost_cm'], self.plan['cost_px']/self.geometry.pixels_per_cm)

    def test_height_projection_and_world_pixel_roundtrip(self):
        K, rotation, translation, old_plane, table_to_image = camera_geometry()
        plane = dict(matrix=K, normal=old_plane['normal'], distance_cm=old_plane['distance_cm'])
        xy = np.array([[-30., -15.], [50., -10.], [45., 35.], [-20., 40.]])
        for height in (0., 6.7, 12.):
            pixels = project(np.column_stack([xy, np.full(4, height)]), K, rotation, translation)
            corrected = cv2.perspectiveTransform(pixels[None],
                np.linalg.inv(table_to_image)@camera.height_correction(height, plane))[0]
            np.testing.assert_allclose(corrected, xy, atol=1e-8)
        points = np.array([[20., 30.], [40., 50.]])
        np.testing.assert_allclose(self.geometry.pixel_to_world(self.geometry.world_to_pixel(points)), points)

    def test_entire_mission_sequence_with_fake_robot_telemetry(self):
        config = deepcopy(self.config)
        models = {r: ekf.WheelModel.simulation() for r in config['robots']}
        loc = ekf.Localization(models, config['ekf'], config['kidnapping'])
        for role in models:
            initial = self.geometry.pixel_to_world(self.plan['paths_px'][role+'_pickup'][0])
            loc.filters[role].initialize(np.r_[initial, 0.], 1.)
        fleet = MagicMock()
        fleet.start_docking.side_effect = [1, 2]
        mission = Mission(config, self.geometry, self.network, self.plan, models, fleet, loc)
        telemetry = {r: dict(targets=(0, 0), proximity=[0]*7,
                             docking=dict(token=0, stage=0)) for r in models}
        seen, raw, now = dict(explorer=1., ferry=1.), {}, 1.
        mission.enter('RENDEZVOUS', now)

        def arrive():
            for role, follower in mission.motion.followers.items():
                loc.filters[role].ekf.x = np.r_[follower.points[-1], follower.heading or 0.]
                raw[role] = loc.filters[role].ekf.x.copy()
                seen[role] = now
                follower.done = True

        arrive()
        mission.step(telemetry, raw, seen, now)
        self.assertEqual(mission.phase, 'DOCK_PICKUP')
        telemetry['ferry']['docking'] = dict(token=1, stage=2)
        mission.step(telemetry, raw, seen, now)
        self.assertEqual(mission.phase, 'BOARDING')
        arrive()
        mission.step(telemetry, raw, seen, now)
        now = seen['explorer'] = 2.
        mission.step(telemetry, raw, seen, now)
        self.assertEqual(mission.phase, 'TRANSPORT')
        self.assertIsNotNone(mission.carried_offset)
        arrive()
        mission.step(telemetry, raw, seen, now)
        self.assertEqual(mission.phase, 'DOCK_DROPOFF')
        telemetry['ferry']['docking'] = dict(token=2, stage=2)
        mission.step(telemetry, raw, seen, now)
        self.assertEqual(mission.phase, 'UNBOARDING')
        self.assertIsNone(mission.carried_offset)
        arrive()
        mission.step(telemetry, raw, seen, now)
        self.assertEqual(mission.phase, 'FINAL_WALK')
        arrive()
        commands = mission.step(telemetry, raw, seen, now)
        self.assertEqual(mission.phase, 'DONE')
        self.assertEqual(commands, dict(explorer=(0, 0), ferry=(0, 0)))

    def test_robot_program_transpiles_with_cm_docking_interface(self):
        from tdmclient.repl import TDMConsole
        from tdmclient.util import transpiler_events_to_register
        program = make_robot_program(self.config['docking']['rear_calibration_cm'])
        events = dict(transpiler_events_to_register(TDMConsole.transpile(program)))
        self.assertEqual(events['navstatus'], 12)
        self.assertEqual(events['navdock'], 10)
        self.assertEqual(docking_parameters(self.config['docking'])[:2], [19, 40])

    def test_transport_kidnapping_uses_passenger_and_preserves_rigid_offset(self):
        config = deepcopy(self.config)
        models = {r: ekf.WheelModel.simulation() for r in config['robots']}
        loc = ekf.Localization(models, config['ekf'], config['kidnapping'])
        start = self.geometry.pixel_to_world(self.plan['paths_px']['transport'][0])
        ferry = np.r_[start, 20.]
        offset = np.array([2., 0., 5.])
        loc.filters['ferry'].initialize(ferry, 1.)
        loc.filters['explorer'].initialize(ekf.carried_pose(ferry, offset), 1.)
        fleet = MagicMock()
        mission = Mission(config, self.geometry, self.network, self.plan, models, fleet, loc)
        mission.carried_offset = offset.copy()
        mission.enter('TRANSPORT', 1.)
        relocated = np.r_[self.geometry.pixel_to_world(self.plan['paths_px']['ferry_pickup'][0]), 40.]
        self.assertGreater(np.linalg.norm(relocated[:2]-ferry[:2]), 10.)
        passenger = ekf.carried_pose(relocated, offset)
        telemetry = {role: dict(targets=(0, 0)) for role in models}
        for now in (1.1, 1.4, 1.7, 2.):
            loc.update(telemetry, {'explorer': passenger}, now, now, mission.phase, offset)
        self.assertTrue(loc.detector.pending)
        self.assertTrue(mission.recover_kidnapping(telemetry, 2.))
        self.assertFalse(loc.detector.pending)
        np.testing.assert_allclose(loc.poses['ferry'], relocated)
        np.testing.assert_allclose(loc.poses['explorer'], passenger)
        np.testing.assert_allclose(mission.carried_offset, offset)
        self.assertEqual(mission.phase, 'TRANSPORT')
        self.assertEqual(mission.motion.replans['ferry'], 1)

    def test_robot_holds_last_command_on_delay_but_explicit_stop_latches(self):
        program = make_robot_program(self.config['docking']['rear_calibration_cm'])
        env = dict(onevent=lambda f: f, timer_period=[0], prox_horizontal=[0]*7, emit=lambda *args: None)
        exec(program, env)
        centre_handler = env['button_center']
        env['button_center'] = 0
        env['navresume']()
        env['navcmd'](100, 100)
        for _ in range(50):
            env['timer0']()
        self.assertEqual(env['stopped'], 0)
        self.assertEqual((env['motor_left_target'], env['motor_right_target']), (100, 100))
        env['button_center'] = 1
        centre_handler()
        env['navcmd'](200, 200)
        self.assertEqual((env['motor_left_target'], env['motor_right_target']), (0, 0))

    def test_final_stop_waits_for_real_acknowledgement(self):
        config = deepcopy(self.config)
        fleet = RobotFleet(config, 'not run')
        nodes = {role: MagicMock() for role in config['robots']}
        with patch('navigation.robot_connection.time.monotonic', return_value=10.):
            fleet.stop()
        fleet._send_stops(nodes, 10.)
        fleet._send_stops(nodes, 10.3)
        self.assertFalse(fleet.stop_confirmed.is_set())
        for role in nodes:
            self.assertEqual(nodes[role].send_send_events.call_count, 2)
            fleet.telemetry[role].update(time=10.4, stop=3, targets=(0, 0))
        fleet._send_stops(nodes, 10.5)
        self.assertTrue(fleet.stop_confirmed.is_set())
        fleet.command({role: (100, 100) for role in nodes})
        self.assertTrue(all(targets==(0, 0) for targets in fleet.targets.values()))

    def test_plot_functions_return_figures_without_show(self):
        import matplotlib.pyplot as plt
        from navigation.visualization import plot_boxes, plot_segmentation, plot_graph, plot_estimates
        with patch.object(plt, 'show', side_effect=AssertionError('Unexpected display')):
            figures = [plot_boxes(self.top, self.network.terrain.boxes),
                       plot_segmentation(self.top, self.network.terrain.segmentation),
                       plot_graph(self.top, self.network, self.plan),
                       plot_estimates([0, 1], np.zeros((2, 3)), np.zeros((2, 3)), np.tile(np.eye(3), (2, 1, 1)))]
        self.assertTrue(all(fig.axes for fig in figures))
        for fig in figures:
            plt.close(fig)

class PortabilityTests(unittest.TestCase):
    def test_every_configured_asset_is_inside_this_repository(self):
        config = load_config()
        files = [ROOT/config['robot_registry'], ROOT/config['camera']['recorded_image']]
        files.extend(ROOT/p['calibration'] for p in config['camera']['profiles'].values())
        files.extend(item['calibration'] for item in robot_assignments(config).values())
        for file in files:
            self.assertTrue(file.is_file(), file)
            self.assertTrue(file.resolve().is_relative_to(ROOT))

    def test_cm_degree_prediction_and_covariance_are_consistent(self):
        estimator = ekf.PoseEKF(9.5, state=[0., 0., 90.])
        estimator.predict(10., 10., 2.)
        np.testing.assert_allclose(estimator.x, [0., 20., 90.], atol=1e-10)
        self.assertGreaterEqual(np.linalg.eigvalsh(estimator.P).min(), 0.)
        estimator.x[2] = 179.
        self.assertTrue(estimator.update(np.array([0., 20., -179.]), np.diag([1., 1., 16.])))
        self.assertLess(abs(ekf.wrap(estimator.x[2]-180)), 2.)


class RecoveryAndDockingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        land = np.zeros((150, 200), np.uint8)
        land[:, :50] = 255
        sea = np.zeros_like(land, bool)
        sea[10:140, 70:190] = True
        self.network = SimpleNamespace(
            nodes=[], adjacency={}, passenger_island=0,
            terrain=SimpleNamespace(mask=land, sea_free=sea, clearance_cm=20., pixels_per_cm=1.))
        self.geometry = SimpleNamespace(pixels_per_cm=1.,
            world_to_pixel=lambda p: np.asarray(p)[..., :2], pixel_to_world=lambda p: np.asarray(p))

    def test_recovery_escapes_clearance_margin_without_crossing_land(self):
        before = self.network.terrain.sea_free.copy()
        route = path_planning.replan_path(self.network, self.geometry, [60., 60., 0.], [160., 60.])
        np.testing.assert_array_equal(route[0], [60., 60.])
        np.testing.assert_array_equal(route[-1], [160., 60.])
        self.assertGreaterEqual(len(route), 3)
        self.assertTrue(terrain_map.segment_is_free(route[0], route[1], self.network.terrain.mask==0))
        for a, b in zip(route[1:], route[2:]):
            self.assertTrue(terrain_map.segment_is_free(a, b, self.network.terrain.sea_free))
        np.testing.assert_array_equal(before, self.network.terrain.sea_free)

    def test_escape_does_not_allow_a_start_inside_actual_cardboard(self):
        with self.assertRaisesRegex(ValueError, 'outside accessible terrain'):
            path_planning.replan_path(self.network, self.geometry, [40., 60., 0.], [160., 60.])

    def test_camera_hidden_releases_relocalization_and_astar_uses_predicted_pose(self):
        models = {role: ekf.WheelModel.simulation() for role in ('explorer', 'ferry')}
        loc = ekf.Localization(models, self.config['ekf'], self.config['kidnapping'])
        for tracker in loc.filters.values():
            tracker.initialize([60., 60., 0.], 1.)
        loc.last_seen = dict(explorer=1., ferry=1.)
        loc.detector.pending, loc.detector.started = True, 1.
        loc.detector.roles = ('explorer', 'ferry')
        telemetry = {role: dict(targets=(100, 100)) for role in models}
        loc.update(telemetry, {}, 2., 2., 'RENDEZVOUS')
        self.assertFalse(loc.detector.pending)
        self.assertGreater(loc.poses['ferry'][0], 60.)
        controller = movement.NavigationController(self.config, self.geometry, self.network, models)
        controller.followers['ferry'] = controller.path([[160., 60.]])
        controller.retry_replan('ferry', loc.poses['ferry'], 2.)
        self.assertNotIn('ferry', controller.replan_pending)
        np.testing.assert_allclose(controller.replanned_paths['ferry'][0], loc.poses['ferry'][:2])
        # One visible marker must not rearm a two-marker reset while the other is hidden.
        loc.update(telemetry, {'ferry': np.array([120., 80., 30.])}, 2.1, 2.1, 'RENDEZVOUS')
        self.assertFalse(loc.detector.pending)

    def robot_program(self):
        program = make_robot_program(self.config['docking']['rear_calibration_cm'])
        env = dict(onevent=lambda f: f, timer_period=[0], prox_horizontal=[0]*7, emit=lambda *args: None)
        exec(program, env)
        centre = env['button_center']
        env['button_center'] = 0
        env['navresume']()
        env['navdock'](1, *docking_parameters(self.config['docking']))
        env['prox']()
        return env, centre

    def test_ten_second_docking_limit_stops_and_reports_success(self):
        env, _ = self.robot_program()
        parameters = docking_parameters(self.config['docking'])
        self.assertEqual(parameters[2:5], [80, 40, 30])
        self.assertEqual(parameters[-1], 100)
        for _ in range(99):
            env['timer0']()
        self.assertEqual(env['dock_stage'], 1)
        self.assertLess(env['motor_left_target'], 0)
        env['timer0']()
        self.assertEqual(env['dock_stage'], 2)
        self.assertEqual((env['motor_left_target'], env['motor_right_target']), (0, 0))
        self.assertEqual(env['dock_settled'], 0)  # No reachable sensor goal required.

    def test_button_cancellation_is_never_treated_as_successful_timeout(self):
        env, centre = self.robot_program()
        env['button_center'] = 1
        centre()
        for _ in range(110):
            env['timer0']()
        self.assertEqual(env['dock_stage'], 4)
        self.assertEqual((env['motor_left_target'], env['motor_right_target']), (0, 0))

    def test_faster_motion_and_closer_obstacle_trigger(self):
        self.assertEqual(self.config['control']['speed_cm_s'], 9.)
        self.assertEqual(self.config['control']['transfer_speed_cm_s'], 3.)
        nav = movement.LocalAvoidance(self.config['avoidance'])
        np.testing.assert_allclose(nav.wheel_speeds([0]*7), [3., 3.])
        self.assertIsNone(nav.step([0, 0, 1500, 0, 0, 0, 0], np.zeros(3), 0.))
        self.assertIsNotNone(nav.step([0, 0, 1900, 0, 0, 0, 0], np.zeros(3), .1))


if __name__ == '__main__':
    unittest.main()
