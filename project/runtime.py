"""Mission actions, resources and interface lifecycle behind the high-level main loop."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .camera import CameraCalibration, CameraStream
from .map import prepare_scene, point_is_free
from .path_planning import plan_remaining_mission
from .ekf import WheelModel, localization_from_scene, relative_pose, wrap
from .movement import NavigationController, outward_heading
from .robot_connection import RobotFleet, robot_assignments, robot_stop_description, StartupHandshake
from .thymio_codes import make_robot_program, docking_parameters
from .visualization import draw_live, plot_graph, VideoRecorder

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_DIR/'project/config.json'


def load_config(path=DEFAULT_CONFIG, camera=None):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    config['_project_dir'] = PROJECT_DIR
    if camera is not None:
        config['camera']['active'] = camera
    profile = config['camera']['active']
    if profile not in config['camera']['profiles']:
        raise ValueError(f'Unknown camera profile {profile!r}.')
    markers = config['markers']
    if len({m['id'] for m in markers.values()}) != len(markers):
        raise ValueError('Marker roles must have distinct IDs.')
    if any(m['size_cm'] <= 0 or m['height_cm'] < 0 for m in markers.values()):
        raise ValueError('Marker sizes must be positive and heights nonnegative.')
    if config['planning']['approach_distance_cm'] <= (
            config['planning']['robot_radius_cm']+config['planning']['margin_cm']):
        raise ValueError('Boarding approach must exceed radius plus margin.')
    return config


class Mission:
    """Prepare actions and evaluate completion; main.step defines state transitions."""
    def __init__(self, config, geometry, network, plan, models, fleet, localization):
        self.config, self.geometry, self.network, self.plan = config, geometry, network, plan
        self.models, self.fleet, self.localization = models, fleet, localization
        self.phase, self.entered = 'CONNECTING', time.monotonic()
        self.motion = NavigationController(config, geometry, network, models)
        self.carried_offset = None
        self.board_valid_since = None
        self.warning_times = {}
        self.kidnapping_count = 0
        self.replan_retry_at = -np.inf

    def warn(self, message, now):
        if now-self.warning_times.get(message, -np.inf) >= 5.:
            print('WARNING: '+message, flush=True)
            self.warning_times[message] = now

    def enter(self, phase, now):
        print(f'{self.phase} -> {phase}', flush=True)
        self.phase, self.entered = phase, now
        self.motion.reset()
        self.board_valid_since = None
        self.replan_retry_at = -np.inf
        paths, pickup, landing = self.plan['paths_px'], self.plan['pickup'], self.plan['landing']
        poses = self.localization.poses
        if phase == 'RENDEZVOUS':
            # Both robots face outwards; the ferry will then reverse to the shore.
            self.motion.followers = {role: self.motion.path(paths[role+'_pickup'], outward_heading(pickup))
                              for role in ('explorer', 'ferry')}
        elif phase in ('DOCK_PICKUP', 'DOCK_DROPOFF'):
            self.dock_requested = self.dock_token = None
        elif phase == 'BOARDING':
            self.boarding_anchor = poses['ferry'].copy()
            angle = np.deg2rad(self.boarding_anchor[2])
            forward = np.array([np.cos(angle), np.sin(angle)])
            predicted = self.boarding_anchor[:2]+self.config['robots']['ferry']['marker_forward_cm']*forward
            # Infer the marker centre from the current EKF, never a stale camera frame.
            self.boarding_target = predicted.copy()
            self.motion.followers['explorer'] = self.motion.path(
                self.geometry.world_to_pixel(self.boarding_target)[None],
                self.boarding_anchor[2], transfer=True)
        elif phase == 'TRANSPORT':
            self.motion.followers['ferry'] = self.motion.path(paths['transport'], outward_heading(landing))
        elif phase == 'UNBOARDING':
            # Stop using the passenger as a rigid ferry observation before it moves.
            self.carried_offset = None
            self.motion.followers['explorer'] = self.motion.path(np.asarray(landing['land_xy_px'])[None],
                outward_heading(landing), reverse=True, transfer=True)
        elif phase == 'FINAL_WALK':
            self.motion.followers['explorer'] = self.motion.path(paths['final_walk'])

    def replan_remaining(self, now):
        """Choose ports again and atomically replace the affected robot paths."""
        self.fleet.command({role: (0, 0) for role in self.models})
        if now < self.replan_retry_at:
            return
        self.replan_retry_at = now+1.
        self.motion.obstacles[:] = [o for o in self.motion.obstacles if o['expires'] > now]
        try:
            updated = plan_remaining_mission(
                self.network, self.geometry, self.localization.poses, self.plan,
                self.phase, self.motion.obstacles, self.config['avoidance'])
        except ValueError as exc:
            self.warn(str(exc), now)
            return
        if self.phase == 'RENDEZVOUS':
            heading = outward_heading(updated['pickup'])
            followers = {role: self.motion.path(updated['paths_px'][role+'_pickup'], heading)
                         for role in ('explorer', 'ferry')}
            display = {role: updated['paths_px'][role+'_pickup'] for role in followers}
        else:
            followers = {'ferry': self.motion.path(updated['paths_px']['transport'],
                                                   outward_heading(updated['landing']))}
            display = {'ferry': updated['paths_px']['transport']}
        self.plan = updated
        self.motion.reset()
        self.motion.followers, self.motion.replanned_paths = followers, display
        self.board_valid_since = None
        for role in followers:
            self.motion.replans[role] = self.motion.replans.get(role, 0)+1
        pickup, landing = updated['pickup'], updated['landing']
        print('Mission replanned:',
              'pickup sea XY [cm]=', np.round(self.geometry.pixel_to_world(pickup['sea_xy_px']), 1).tolist(),
              'drop-off sea XY [cm]=', np.round(self.geometry.pixel_to_world(landing['sea_xy_px']), 1).tolist(),
              f"remaining cost {updated['cost_cm']:.1f} cm.", flush=True)

    def recover_kidnapping(self, telemetry, now):
        detector = self.localization.detector
        if not detector.pending:
            return False
        self.fleet.command({role: (0, 0) for role in self.models})
        poses = detector.stable_poses(now)
        if poses is None or any(any(s['targets']) for s in telemetry.values()):
            return True
        # Accept the stable relocation, then reselect ports from the new EKF poses.
        # A failed plan keeps both robots paused and retries without using old paths.
        self.localization.relocalize(poses, now, self.carried_offset)
        self.motion.mission_replan_requested = True
        self.replan_retry_at = -np.inf
        self.entered = now
        self.kidnapping_count += 1
        detector.finish()
        print(f'KIDNAPPING relocalized ({self.kidnapping_count}); '
              f'reconsidering remaining {self.phase} ports and routes.', flush=True)
        self.replan_remaining(now)
        return True


    def stop_commands(self):
        return {role: (0, 0) for role in self.models}

    def follow_paths(self, telemetry, now):
        commands = self.stop_commands()
        for role in list(self.motion.followers):
            commands[role] = self.motion.follow(self.phase, role, self.localization.poses[role],
                                                telemetry.get(role, {}), now)
            if self.motion.mission_replan_requested:
                # Port changes replace both paths; discard commands for the old plan.
                self.replan_remaining(now)
                return self.stop_commands()
        return commands

    def follow_pickup_paths(self, telemetry, now):
        return self.follow_paths(telemetry, now)

    def both_robots_arrived(self):
        return bool(self.motion.followers) and all(f.done for f in self.motion.followers.values())

    def follow_crossing_path(self, telemetry, now):
        return self.follow_paths(telemetry, now)

    def ferry_arrived(self):
        return self.motion.followers['ferry'].done

    def dock_ferry(self, telemetry, now):
        """Queue one request per docking phase; RobotFleet retries the same token."""
        if self.dock_token is None:
            self.fleet.command(self.stop_commands())
            self.dock_requested = now
            self.dock_token = self.fleet.start_docking('ferry', docking_parameters(self.config['docking']))
            print(f"Rear docking: {self.config['docking']['stop_distance_cm']:.2f} cm on both sensors.")
        elif (telemetry['ferry']['docking']['token'] != self.dock_token and
              now-self.dock_requested > self.config['docking']['ack_timeout_s']):
            self.warn('Dock request not yet acknowledged; retrying.', now)

    def docking_finished(self, telemetry):
        dock = telemetry['ferry']['docking']
        if dock['token'] != self.dock_token:
            return False
        if dock['stage'] in (3, 4):
            raise RuntimeError('Rear docking timed out or was cancelled.')
        if dock['stage'] != 2:
            return False
        if dock.get('settled', self.config['docking']['stable_updates']) < self.config['docking']['stable_updates']:
            print(f"Docking assumed complete after {self.config['docking']['timeout_s']:g} s; "
                  'ferry motors stopped.', flush=True)
        return True

    def board_passenger(self, now):
        return self.follow_paths({}, now)

    def passenger_aboard(self, now):
        passenger = self.localization.poses['explorer']
        control = self.config['control']
        valid = (self.motion.followers['explorer'].done and
                 np.linalg.norm(passenger[:2]-self.boarding_target) <= control['boarding_confirmation_cm'] and
                 abs(wrap(passenger[2]-self.boarding_anchor[2])) <= control['heading_tolerance_deg'])
        if not valid:
            self.board_valid_since = None
        elif self.board_valid_since is None:
            self.board_valid_since = now
        elif now-self.board_valid_since >= control['boarding_confirmation_s']:
            self.carried_offset = relative_pose(self.localization.poses['ferry'], passenger)
            print('Passenger aboard; relative pose [cm, cm, deg]:', np.round(self.carried_offset, 2))
            return True
        return False

    def unboard_passenger(self, now):
        return self.follow_paths({}, now)

    def passenger_on_land(self):
        if not self.motion.followers['explorer'].done:
            return False
        passenger = self.localization.poses['explorer']
        target = self.geometry.pixel_to_world(self.plan['landing']['land_xy_px'])
        return (np.linalg.norm(passenger[:2]-target) <= self.config['control']['boarding_confirmation_cm'] and
                point_is_free(self.geometry.world_to_pixel(passenger[:2]), self.network.terrain.land_free))

    def follow_pizza_path(self, telemetry, now):
        return self.follow_paths(telemetry, now)

    def pizza_reached(self):
        return self.motion.followers['explorer'].done


def monitor(mission, telemetry, now):
    """Warnings continue the run; explicit button/laptop STOP remains latched."""
    for role, status in telemetry.items():
        if status['stop'] in (1, 3) or status.get('centre_pressed') == 1:
            raise RuntimeError(f'{role}: {robot_stop_description(status)}')
        if now-status['time'] > mission.config['runtime']['telemetry_timeout_s']:
            mission.warn(f'{role}: telemetry missing; continuing.', now)
        if (status.get('command_age_s') or 0) >= 2.:
            mission.warn(f'{role}: command delivery delayed; robot keeps its last command.', now)
    for role, tracker in mission.localization.filters.items():
        if not tracker.initialized:
            continue
        if now-tracker.last_camera > mission.config['ekf']['blind_limit_s']:
            mission.warn(f'{role}: camera correction is old; using odometry.', now)
        sigma = np.sqrt(np.linalg.eigvalsh(tracker.ekf.P[:2, :2]).max())
        if sigma > mission.config['ekf']['max_position_std_cm']:
            mission.warn(f'{role}: position uncertainty is large.', now)


def save_log(rows, path):
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print('Log:', path)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description='Run the cooperative Thymio mission.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--camera', help='Configured profile, e.g. thymio or amaury')
    parser.add_argument('--image', type=Path, help='Recorded image: vision and planning only; never connects robots')
    parser.add_argument('--plan-only', action='store_true', help='Use the live camera without connecting robots')
    parser.add_argument('--sample', action='store_true', help='Click cardboard before segmentation')
    parser.add_argument('--no-window', action='store_true', help='No live window; Ctrl+C stops the mission')
    args = parser.parse_args(argv)
    if args.sample and args.no_window:
        parser.error('--sample needs an interactive window')
    return args


class ProjectSession:
    """Own resources, measurements and logs; main.py chooses the mission actions."""
    WINDOW = 'Thymio mission - Space/S: stop | R: restart | Q/Esc: quit'

    def __init__(self, config, image_path=None, plan_only=False, show_window=True):
        self.config, self.image_path = config, image_path
        self.plan_only, self.show_window = plan_only or image_path is not None, show_window
        self.root = Path(config['_project_dir'])
        self.output = self.root/config['runtime']['output_dir']
        self.camera = self.robots = self.recording = self.mission = None
        self.running, self.restart_requested = True, False
        self.rows, self.view = [], None
        self.scene_index = 0
        self.captured = self.last_print = self.last_log = -np.inf

    def __enter__(self):
        self.began = time.monotonic()
        return self

    def __exit__(self, error_type, error, traceback):
        self.running = False
        interrupted = isinstance(error, KeyboardInterrupt)
        if error is not None:
            if self.mission is not None:
                self.mission.phase = 'STOPPED' if interrupted else 'ERROR'
            print('Interrupted; sending STOP to both robots.' if interrupted else f'STOP: {error}', flush=True)
        # ExitStack runs all cleanup callbacks even if one fails. Stop robots first.
        with ExitStack() as cleanup:
            cleanup.callback(save_log, self.rows, self.output/'mission_log.csv')
            if self.show_window:
                cleanup.callback(cv2.destroyAllWindows)
            if self.camera is not None:
                cleanup.callback(self.camera.close)
            if self.recording is not None:
                cleanup.callback(self.recording.close)
            if self.robots is not None:
                cleanup.callback(self.close_robots)
        return interrupted

    def close_robots(self):
        stopped = self.robots.close()
        if self.mission is not None and self.mission.phase == 'DONE':
            if stopped:
                print('Pizza reached. Both robots confirmed targets (0, 0).', flush=True)
            else:
                self.mission.phase = 'STOP_UNCONFIRMED'

    def prepare_map(self, sample_colour=False):
        profile = self.config['camera']['profiles'][self.config['camera']['active']]
        self.calibration = CameraCalibration(self.root/profile['calibration'])
        if self.image_path is not None:
            raw = cv2.imread(str(self.image_path))
            if raw is None:
                raise FileNotFoundError(self.image_path)
            image = self.calibration.undistort(raw)
        else:
            self.camera = CameraStream(profile, self.calibration, self.config['aruco_dictionary'],
                                       self.config['runtime']['camera_period_s'])
            image, _ = self.camera.open()
            raw = self.camera.raw_image()
        self.geometry, self.network, self.plan, self.top_image = prepare_scene(
            image, self.calibration, self.config, sample_colour)
        self.initial_image = image
        self.output.mkdir(parents=True, exist_ok=True)
        self.save_scene_capture(raw)

    def save_scene_capture(self, raw):
        """Save the map's raw input and processing settings alongside its mission log."""
        suffix = f'_{self.scene_index:03d}' if self.scene_index else ''
        name = 'mission_camera' + suffix
        path = self.output/(name+'.png')
        try:
            if raw is None or not cv2.imwrite(str(path), raw):
                raise RuntimeError(f'Cannot save raw camera image: {path}')
            settings = deepcopy({k:v for k,v in self.config.items() if k != '_project_dir'})
            colour_file = self.root/settings['segmentation']['sample_file'].format(camera=settings['camera']['active'])
            if colour_file.is_file():
                settings['segmentation']['cardboard_bgr'] = json.loads(colour_file.read_text(encoding='utf-8'))['bgr']
            settings['_capture'] = dict(image_space='raw', scene_index=self.scene_index,
                                         session_time_s=time.monotonic()-self.began,
                                         source='recorded image' if self.image_path is not None else 'camera')
            (self.output/('config_log'+suffix+'.json')).write_text(
                json.dumps(settings, indent=2)+'\n', encoding='utf-8')
            print('Raw camera image:', path, flush=True)
        except Exception as exc:
            print(f'WARNING: camera snapshot not saved: {exc}', flush=True)

    def show_plan(self):
        figure = plot_graph(self.top_image, self.network, self.plan)
        try:
            figure.savefig(self.output/'planned_route.png', bbox_inches='tight')
            if self.show_window:
                import matplotlib.pyplot as plt
                plt.show()
        finally:
            import matplotlib.pyplot as plt
            plt.close(figure)
        return self.plan

    def connect_robots(self):
        assignments = robot_assignments(self.config)
        self.models = {role: WheelModel.load(item['calibration']) for role, item in assignments.items()}
        self.robots = RobotFleet(self.config, make_robot_program(self.config['docking']['rear_calibration_cm']))
        self.localization = localization_from_scene(self.models, self.config, self.geometry,
                                                     self.initial_image, time.monotonic())
        self.mission = Mission(self.config, self.geometry, self.network, self.plan,
                               self.models, self.robots, self.localization)
        self.startup = StartupHandshake(self.config['robots'], self.config['runtime'])
        self.raw_poses, self.last_seen = self.localization.poses, dict(self.localization.last_seen)
        self.recording = VideoRecorder(self.output/'mission_video.mp4',
                                       self.config['runtime'].get('record_video', True),
                                       self.config['runtime'].get('video_fps', 10.))
        self.camera.start(self.geometry)
        if self.show_window:
            cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(self.WINDOW, min(self.geometry.size[0], 1000), min(self.geometry.size[1], 800))
        self.robots.connect()
        print('Automatic mission. Positions: cm; headings: deg. '
              'Centre/Space/S: stop; R: rebuild map and restart; Q/Esc/interrupt: quit.')

    def read_sensors(self):
        camera, telemetry = self.camera.snapshot(), self.robots.snapshot()
        if self.robots.message.startswith('Robot connection failed'):
            raise RuntimeError(self.robots.message)
        self.telemetry = telemetry
        if camera['error']:
            self.mission.warn(f"Camera unavailable: {camera['error']}; continuing with odometry.", time.monotonic())
        if self.mission.phase == 'DONE':
            self.robots.stop()
        return camera, telemetry

    @property
    def paused(self):
        return self.mission.phase in ('PAUSED', 'DONE')

    def update_localization(self, camera, telemetry, now):
        if self.paused:
            return
        observations = {}
        if camera['captured'] > self.captured:
            self.captured, observations = camera['captured'], camera['poses']
            for role, pose in observations.items():
                self.raw_poses[role], self.last_seen[role] = pose, self.captured
        self.localization.update(telemetry, observations, self.captured, now,
                                 self.mission.phase, self.mission.carried_offset)
        if self.localization.detector.pending:
            self.robots.command(self.mission.stop_commands())

    def show_interface(self, camera, telemetry, now):
        if not self.show_window and not self.recording.enabled:
            return
        image = camera['image'] if camera['image'] is not None else self.top_image
        self.view = draw_live(image, self.mission, self.localization, self.raw_poses)
        cv2.putText(self.view, f'Log time: {now-self.began:.1f} s', (10, self.view.shape[0]-12),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        if self.show_window:
            cv2.imshow(self.WINDOW, self.view)

    def read_controls(self, telemetry):
        key = cv2.waitKey(1)&255 if self.show_window else -1
        if self.show_window and (key in (ord('q'), 27) or
                cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE) < 1):
            return 'quit'
        if key in (ord('r'), ord('R')):
            return 'restart'
        if key in (ord(' '), ord('s'), ord('S')):
            return 'stop'
        if not self.paused and any(s.get('centre_pressed') == 1 or
                (self.mission.phase != 'CONNECTING' and s['stop'] in (1, 3))
                for s in telemetry.values()):
            return 'stop'
        if not self.show_window and self.paused:
            return 'quit'
        return None

    def stop(self):
        self.robots.stop()
        self.mission.phase = 'PAUSED'
        self.restart_requested = False
        print('STOP: rearrange robots/map, then press R to rebuild and restart.', flush=True)

    def request_restart(self):
        self.stop()
        self.restart_requested = True
        print('Restart requested; waiting for STOP confirmation.', flush=True)

    def restart_when_stopped(self):
        if not self.robots.stop_confirmed.is_set():
            return
        self.restart_requested = False
        previous = self.geometry
        try:
            self.camera.pause_processing()
            for _ in range(3):
                image, _ = self.camera.read()
            raw = self.camera.raw_image()
            geometry, network, plan, top = prepare_scene(image, self.calibration, self.config)
            localization = localization_from_scene(self.models, self.config, geometry, image, time.monotonic())
            mission = Mission(self.config, geometry, network, plan, self.models, self.robots, localization)
            self.camera.start(geometry)
            self.robots.reset_for_restart()
        except Exception as exc:
            self.camera.pause_processing()
            self.camera.start(previous)
            print(f'Restart failed: {exc}. Robots remain stopped; press R to retry.', flush=True)
            return
        self.geometry, self.network, self.plan, self.top_image = geometry, network, plan, top
        self.localization, self.mission = localization, mission
        self.startup = StartupHandshake(self.config['robots'], self.config['runtime'])
        self.raw_poses, self.last_seen = localization.poses, dict(localization.last_seen)
        self.captured = -np.inf
        # Discard the display made with the old reference frame before recording.
        self.view = None
        self.scene_index += 1
        self.save_scene_capture(raw)
        print('Map rebuilt. Starting a new mission without uploading robot programs.', flush=True)

    def ready_to_run(self, telemetry, now):
        if self.mission.phase != 'CONNECTING':
            return True
        if now-self.mission.entered > self.config['runtime']['startup_timeout_s']:
            raise RuntimeError('Startup timed out; check robot connections.')
        if not self.robots.connected or not all(f.initialized for f in self.localization.filters.values()):
            return False
        if not self.startup.position_checked:
            for role, pose in self.localization.poses.items():
                expected = self.geometry.pixel_to_world(self.plan['paths_px'][role+'_pickup'][0])
                if np.linalg.norm(pose[:2]-expected) > self.config['planning']['max_pose_snap_cm']:
                    raise RuntimeError(f'{role} moved since planning; rebuild the map.')
            self.startup.position_checked = True
        if not self.startup.poll(self.robots, telemetry, now):
            return False
        self.mission.enter('RENDEZVOUS', now)
        return True

    def check_robot_status(self, telemetry, now):
        monitor(self.mission, telemetry, now)
        if now-self.captured > 2:
            self.mission.warn('Camera stream stale; continuing with odometry.', now)

    def recover_kidnapping(self, telemetry, now):
        return self.mission.recover_kidnapping(telemetry, now)

    def record_video_and_log(self, now):
        if self.view is not None:
            self.recording.write(self.view, now)
        if now-self.last_log >= .2:
            for role, tracker in self.localization.filters.items():
                if not tracker.initialized:
                    continue
                pose, raw = tracker.ekf.x, self.raw_poses.get(role, np.full(3, np.nan))
                status, motion = self.telemetry[role], self.mission.motion
                self.rows.append(dict(time_s=now-self.began, robot=role, phase=self.mission.phase,
                    camera_x_cm=raw[0], camera_y_cm=raw[1], camera_heading_deg=raw[2],
                    x_cm=pose[0], y_cm=pose[1], heading_deg=pose[2],
                    std_x_cm=np.sqrt(tracker.ekf.P[0, 0]), std_y_cm=np.sqrt(tracker.ekf.P[1, 1]),
                    std_heading_deg=np.sqrt(tracker.ekf.P[2, 2]),
                    target_left=status['targets'][0], target_right=status['targets'][1],
                    robot_stop_code=status['stop'], command_age_s=status.get('command_age_s'),
                    telemetry_age_s=now-status['time'], camera_age_s=now-self.last_seen[role],
                    ferry_camera_source=self.localization.source,
                    local_state='MISSION_REPLAN' if motion.mission_replan_requested else
                        'REPLAN_WAIT' if role in motion.replan_pending else
                        motion.local_nav[role].state if role in motion.local_nav else 'GLOBAL',
                    replans=motion.replans.get(role, 0), kidnapping_recoveries=self.mission.kidnapping_count))
            self.last_log = now
        if now-self.last_print >= self.config['runtime']['print_period_s']:
            print(self.mission.phase, '|', self.localization.source, '|',
                  {r: np.round(p, 2).tolist() for r, p in self.localization.poses.items()},
                  '| targets:', {r: s['targets'] for r, s in self.telemetry.items()},
                  '| command age:', {r: s.get('command_age_s') for r, s in self.telemetry.items()}, flush=True)
            self.last_print = now

    def wait_next_cycle(self, started):
        time.sleep(max(0., self.config['runtime']['control_period_s']-(time.monotonic()-started)))
