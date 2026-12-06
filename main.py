"""Run the mission: meet, dock, board, cross, dock, unboard and reach the pizza.

Run with ``python main.py`` from this folder, or import the modules in the report.
All host-side physical values use cm, seconds and anticlockwise degrees.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

if __package__:
    from .navigation.camera import CameraCalibration, CameraStream, MapGeometry, detect_markers
    from .navigation.map import segment_land, build_terrain, point_is_free
    from .navigation.path_planning import build_graph, plan_mission, plan_remaining_mission
    from .navigation.ekf import WheelModel, Localization, relative_pose, wrap
    from .navigation.movement import NavigationController, outward_heading
    from .navigation.robot_connection import RobotFleet, robot_assignments, robot_stop_description, StartupHandshake
    from .navigation.thymio_codes import make_robot_program, docking_parameters
    from .navigation.visualization import choose_cardboard_colour, draw_live, plot_graph, VideoRecorder
else:
    from navigation.camera import CameraCalibration, CameraStream, MapGeometry, detect_markers
    from navigation.map import segment_land, build_terrain, point_is_free
    from navigation.path_planning import build_graph, plan_mission, plan_remaining_mission
    from navigation.ekf import WheelModel, Localization, relative_pose, wrap
    from navigation.movement import NavigationController, outward_heading
    from navigation.robot_connection import RobotFleet, robot_assignments, robot_stop_description, StartupHandshake
    from navigation.thymio_codes import make_robot_program, docking_parameters
    from navigation.visualization import choose_cardboard_colour, draw_live, plot_graph, VideoRecorder


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_DIR/'navigation/config.json'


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


def prepare_scene(image, calibration, config, sample=False):
    """The same independent steps can be called separately in a notebook."""
    detected = detect_markers(image, config['aruco_dictionary'])
    geometry = MapGeometry.from_markers(detected, calibration.new_matrix,
                                       (image.shape[1], image.shape[0]), config)
    observed = geometry.observe(image, config['aruco_dictionary'])
    colour_file = PROJECT_DIR/config['segmentation']['sample_file'].format(camera=config['camera']['active'])
    colour = config['segmentation']['cardboard_bgr']
    if colour_file.is_file():
        colour = json.loads(colour_file.read_text(encoding='utf-8'))['bgr']
    if sample:
        selected = choose_cardboard_colour(observed['image'], config['segmentation']['sample_radius_px'])
        if selected is not None:
            colour = selected.tolist()
            colour_file.parent.mkdir(parents=True, exist_ok=True)
            colour_file.write_text(json.dumps({'bgr': colour}, indent=2)+'\n', encoding='utf-8')
    segmentation = segment_land(observed['image'], detected, geometry, config['segmentation'], colour)
    terrain = build_terrain(segmentation, geometry.pixels_per_cm, config['map'], config['planning'])
    missing = set(config['robots'])-set(observed['poses'])
    if missing:
        raise ValueError(f'Missing initial robot markers: {sorted(missing)}')
    starts = {role: geometry.world_to_pixel(pose[:2]) for role, pose in observed['poses'].items()}
    network = build_graph(terrain, starts, config['planning'])
    pizza_id = config['markers']['pizzeria']['id']
    if pizza_id not in detected:
        raise ValueError(f'Missing pizza marker {pizza_id}.')
    pizza = geometry.marker_points(detected[pizza_id], pizza_id).mean(axis=0)
    plan = plan_mission(network, pizza)
    print(f"Map: {len(terrain.boxes)} boxes, {len(network.nodes)} nodes, "
          f"{len(network.boarding)} ports; route cost {plan['cost_cm']:.1f} cm.")
    print(f"Saturation threshold: {segmentation['threshold']:.3f}; "
          f"cardboard HSV: {segmentation['cardboard_hsv'].tolist()}")
    return geometry, network, plan, observed['image']


class Mission:
    """Mission decisions are kept here; geometry and motor calculations live in modules."""
    def __init__(self, config, geometry, network, plan, models, fleet, localization):
        self.config, self.geometry, self.network, self.plan = config, geometry, network, plan
        self.models, self.fleet, self.localization = models, fleet, localization
        self.phase, self.entered = 'CONNECTING', time.monotonic()
        self.motion = NavigationController(config, geometry, network, models)
        self.carried_offset = None
        self.board_valid_since = None
        self.marker_centres, self.warning_times = {}, {}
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
            self.fleet.command({role: (0, 0) for role in self.models})
            self.dock_requested = now
            self.dock_token = self.fleet.start_docking('ferry', docking_parameters(self.config['docking']))
            print(f"Rear docking: {self.config['docking']['stop_distance_cm']:.2f} cm on both sensors.")
        elif phase == 'BOARDING':
            self.boarding_anchor = poses['ferry'].copy()
            angle = np.deg2rad(self.boarding_anchor[2])
            forward = np.array([np.cos(angle), np.sin(angle)])
            predicted = self.boarding_anchor[:2]+self.config['robots']['ferry']['marker_forward_cm']*forward
            self.boarding_target = self.marker_centres.get('ferry', predicted).copy()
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

    def step(self, telemetry, raw_poses, last_seen, now):
        commands = {role: (0, 0) for role in self.models}
        control = self.config['control']
        if self.phase in ('CONNECTING', 'DONE'):
            return commands

        if self.motion.mission_replan_requested:
            self.replan_remaining(now)
            return commands

        if self.phase in ('DOCK_PICKUP', 'DOCK_DROPOFF'):
            dock = telemetry['ferry']['docking']
            if dock['token'] != self.dock_token:
                if now-self.dock_requested > self.config['docking']['ack_timeout_s']:
                    self.warn('Dock request not yet acknowledged; retrying.', now)
                return commands
            if dock['stage'] in (3, 4):
                raise RuntimeError('Rear docking timed out or was cancelled.')
            if dock['stage'] == 2:
                if dock.get('settled', self.config['docking']['stable_updates']) < self.config['docking']['stable_updates']:
                    print(f"Docking assumed complete after {self.config['docking']['timeout_s']:g} s; "
                          'ferry motors stopped.', flush=True)
                self.enter('BOARDING' if self.phase=='DOCK_PICKUP' else 'UNBOARDING', now)
            return commands

        if self.phase in ('BOARDING', 'UNBOARDING') and (
                now-last_seen['explorer'] > control['transfer_camera_age_s']):
            self.board_valid_since = None
            self.warn('Waiting for a fresh passenger observation before crossing the shoreline.', now)
            return commands

        for role in list(self.motion.followers):
            commands[role] = self.motion.follow(self.phase, role, self.localization.poses[role], telemetry[role], now)
            if self.motion.mission_replan_requested:
                # Discard commands computed for the old passenger path this cycle.
                self.replan_remaining(now)
                return {role: (0, 0) for role in self.models}

        if self.phase == 'BOARDING':
            passenger = raw_poses.get('explorer')
            valid = passenger is not None and self.motion.followers['explorer'].done
            if valid:
                valid = (np.linalg.norm(passenger[:2]-self.boarding_target) <= control['boarding_confirmation_cm']
                         and abs(wrap(passenger[2]-self.boarding_anchor[2])) <= control['heading_tolerance_deg'])
            if not valid:
                self.board_valid_since = None
            elif self.board_valid_since is None:
                self.board_valid_since = last_seen['explorer']
            elif last_seen['explorer']-self.board_valid_since >= control['boarding_confirmation_s']:
                self.carried_offset = relative_pose(self.boarding_anchor, passenger)
                print('Passenger aboard; relative pose [cm, cm, deg]:', np.round(self.carried_offset, 2))
                self.enter('TRANSPORT', now)
                return {role: (0, 0) for role in self.models}
            return commands

        if self.motion.followers and all(follower.done for follower in self.motion.followers.values()):
            if self.phase == 'UNBOARDING':
                passenger = raw_poses.get('explorer')
                target = self.geometry.pixel_to_world(self.plan['landing']['land_xy_px'])
                if passenger is None or np.linalg.norm(passenger[:2]-target) > control['boarding_confirmation_cm']:
                    return commands
                if not point_is_free(self.geometry.world_to_pixel(passenger[:2]), self.network.terrain.land_free):
                    return commands
                self.localization.filters['explorer'].initialize(passenger, now, self.localization.camera_covariance)
            following_phase = {'RENDEZVOUS': 'DOCK_PICKUP', 'TRANSPORT': 'DOCK_DROPOFF',
                               'UNBOARDING': 'FINAL_WALK', 'FINAL_WALK': 'DONE'}[self.phase]
            self.enter(following_phase, now)
            return {role: (0, 0) for role in self.models}
        return commands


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


def restart_mission(camera, calibration, config, models, fleet, previous_geometry):
    """Rebuild vision and mission state; retain the camera, TDM and robot programs."""
    camera.pause_processing()
    try:
        # Discard buffered frames after the user has rearranged the scene.
        for _ in range(3):
            image, _ = camera.read()
        geometry, network, plan, top = prepare_scene(image, calibration, config)
        localization = Localization(models, config['ekf'], config['kidnapping'])
        mission = Mission(config, geometry, network, plan, models, fleet, localization)
        startup = StartupHandshake(config['robots'], config['runtime'])
        camera.start(geometry)
        fleet.reset_for_restart()
        return mission, startup, top
    except Exception:
        # A missing marker or failed plan leaves robots stopped and R available.
        camera.pause_processing()
        camera.start(previous_geometry)
        raise


def run(config, image_path=None, plan_only=False, sample=False, show_window=True):
    profile = config['camera']['profiles'][config['camera']['active']]
    calibration = CameraCalibration(PROJECT_DIR/profile['calibration'])
    camera, fleet, mission = None, None, None
    recording = None
    rows, began = [], time.monotonic()
    output = PROJECT_DIR/config['runtime']['output_dir']
    try:
        # 1. Observe and plan. Recorded images can exercise this part without robots.
        if image_path is not None:
            raw = cv2.imread(str(image_path))
            if raw is None:
                raise FileNotFoundError(image_path)
            image = calibration.undistort(raw)
            plan_only = True
        else:
            camera = CameraStream(profile, calibration, config['aruco_dictionary'], config['runtime']['camera_period_s'])
            image, _ = camera.open()
        geometry, network, plan, top_image = prepare_scene(image, calibration, config, sample)
        output.mkdir(parents=True, exist_ok=True)
        if plan_only:
            figure = plot_graph(top_image, network, plan)
            figure.savefig(output/'planned_route.png', bbox_inches='tight')
            if show_window:
                import matplotlib.pyplot as plt
                plt.show()
            return plan

        # 2. Connect the named robots and initialize the two pose estimators.
        recording = VideoRecorder(output/'mission_video.mp4',
                                  config['runtime'].get('record_video', True),
                                  config['runtime'].get('video_fps', 10.))
        assignments = robot_assignments(config)
        models = {role: WheelModel.load(item['calibration']) for role, item in assignments.items()}
        program = make_robot_program(config['docking']['rear_calibration_cm'])
        fleet = RobotFleet(config, program)
        localization = Localization(models, config['ekf'], config['kidnapping'])
        mission = Mission(config, geometry, network, plan, models, fleet, localization)
        startup = StartupHandshake(config['robots'], config['runtime'])
        camera.start(geometry)
        fleet.connect()
        raw_poses, last_seen = {}, {role: -np.inf for role in models}
        captured, last_print, last_log = -np.inf, -np.inf, -np.inf
        window = 'Thymio mission - Space/S: stop | R: restart | Q/Esc: quit'
        if show_window:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(window, min(geometry.size[0], 1000), min(geometry.size[1], 800))
        print('Automatic mission. Positions: cm; headings: deg. '
              'Centre/Space/S: stop; R: rebuild map and restart; Q/Esc/interrupt: quit.')
        restart_pending = False

        while True:
            now, snapshot, telemetry = time.monotonic(), camera.snapshot(), fleet.snapshot()
            if snapshot['error']:
                raise RuntimeError(snapshot['error'])
            if fleet.message.startswith('Robot connection failed'):
                raise RuntimeError(fleet.message)

            # Keep the interface and TDM alive after STOP or completion.
            if mission.phase == 'DONE':
                fleet.stop()
                if not show_window:
                    break
            elif mission.phase != 'PAUSED' and any(
                    s.get('centre_pressed') == 1 or
                    (mission.phase != 'CONNECTING' and s['stop'] in (1, 3))
                    for s in telemetry.values()):
                fleet.stop()
                mission.phase = 'PAUSED'
                print('STOP: robot centre/local stop. Rearrange the scene, then press R.', flush=True)
            if show_window or recording.enabled:
                display = snapshot['image'] if snapshot['image'] is not None else top_image
                view = draw_live(display, mission, localization, raw_poses)
                cv2.putText(view, f'Log time: {now-began:.1f} s', (10, view.shape[0]-12),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                recording.write(view, now)
                if show_window:
                    cv2.imshow(window, view)
            if show_window:
                key = cv2.waitKey(1)&255
                if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)<1:
                    break
                if key in (ord(' '), ord('s'), ord('S'), ord('r'), ord('R')):
                    fleet.stop()
                    mission.phase = 'PAUSED'
                    restart_pending = key in (ord('r'), ord('R'))
                    print('Restart requested; waiting for STOP confirmation.' if restart_pending else
                          'STOP: rearrange robots/map, then press R to rebuild and restart.', flush=True)

            if restart_pending and fleet.stop_confirmed.is_set():
                restart_pending = False
                try:
                    mission, startup, top_image = restart_mission(
                        camera, calibration, config, models, fleet, geometry)
                    geometry, network, plan = mission.geometry, mission.network, mission.plan
                    localization = mission.localization
                    raw_poses, last_seen = {}, {role: -np.inf for role in models}
                    captured = -np.inf
                    print('Map rebuilt. Starting a new mission without uploading robot programs.', flush=True)
                except Exception as exc:
                    print(f'Restart failed: {exc}. Robots remain stopped; press R to retry.', flush=True)
                continue
            if mission.phase in ('PAUSED', 'DONE'):
                if not show_window:
                    break
                time.sleep(config['runtime']['control_period_s'])
                continue
            observations = {}
            if snapshot['captured'] > captured:
                captured, observations = snapshot['captured'], snapshot['poses']
                mission.marker_centres = snapshot['marker_centres']
                for role, pose in observations.items():
                    raw_poses[role], last_seen[role] = pose, captured

            # 3. Fuse applied wheel targets and absolute camera measurements.
            localization.update(telemetry, observations, captured, now, mission.phase, mission.carried_offset)
            if localization.detector.pending:
                fleet.command({role: (0, 0) for role in models})
            if mission.phase == 'CONNECTING':
                if now-mission.entered > config['runtime']['startup_timeout_s']:
                    raise RuntimeError('Startup timed out; check connections and both markers.')
                ready = fleet.connected and all(localization.filters[r].initialized and now-last_seen[r]<.7 for r in models)
                if ready:
                    if not startup.position_checked:
                        for role, pose in localization.poses.items():
                            expected = geometry.pixel_to_world(plan['paths_px'][role+'_pickup'][0])
                            if np.linalg.norm(pose[:2]-expected) > config['planning']['max_pose_snap_cm']:
                                raise RuntimeError(f'{role} moved since planning; rebuild the map.')
                        startup.position_checked = True
                    if startup.poll(fleet, telemetry, now):
                        mission.enter('RENDEZVOUS', now)
            else:
                monitor(mission, telemetry, now)
                if now-captured > 2:
                    mission.warn('Camera stream stale; continuing with odometry.', now)

            # 5. Recover relocation, or execute the current mission phase above.
            recovering = mission.recover_kidnapping(telemetry, now)
            commands = ({role: (0, 0) for role in models} if recovering
                        else mission.step(telemetry, raw_poses, last_seen, now))
            fleet.command(commands)

            if now-last_log >= .2:
                for role, tracker in localization.filters.items():
                    if not tracker.initialized:
                        continue
                    pose, raw = tracker.ekf.x, raw_poses.get(role, np.full(3, np.nan))
                    rows.append(dict(time_s=now-began, robot=role, phase=mission.phase,
                        camera_x_cm=raw[0], camera_y_cm=raw[1], camera_heading_deg=raw[2],
                        x_cm=pose[0], y_cm=pose[1], heading_deg=pose[2],
                        std_x_cm=np.sqrt(tracker.ekf.P[0, 0]), std_y_cm=np.sqrt(tracker.ekf.P[1, 1]),
                        std_heading_deg=np.sqrt(tracker.ekf.P[2, 2]),
                        target_left=telemetry[role]['targets'][0], target_right=telemetry[role]['targets'][1],
                        robot_stop_code=telemetry[role]['stop'], command_age_s=telemetry[role].get('command_age_s'),
                        telemetry_age_s=now-telemetry[role]['time'], camera_age_s=now-last_seen[role],
                        ferry_camera_source=localization.source,
                        local_state='MISSION_REPLAN' if mission.motion.mission_replan_requested else
                            'REPLAN_WAIT' if role in mission.motion.replan_pending else
                            mission.motion.local_nav[role].state if role in mission.motion.local_nav else 'GLOBAL',
                        replans=mission.motion.replans.get(role, 0), kidnapping_recoveries=mission.kidnapping_count))
                last_log = now
            if now-last_print >= config['runtime']['print_period_s']:
                print(mission.phase, '|', localization.source, '|',
                      {r: np.round(p, 2).tolist() for r, p in localization.poses.items()},
                      '| targets:', {r: s['targets'] for r, s in telemetry.items()},
                      '| command age:', {r: s.get('command_age_s') for r, s in telemetry.items()}, flush=True)
                last_print = now
            time.sleep(config['runtime']['control_period_s'])
    except KeyboardInterrupt:
        if mission:
            mission.phase = 'STOPPED'
        print('Interrupted; sending STOP to both robots.', flush=True)
    except Exception as exc:
        if mission:
            mission.phase = 'ERROR'
        print('STOP:', exc, flush=True)
        raise
    finally:
        if recording is not None:
            recording.close()
        # 6. Do not close TDM until fresh telemetry confirms the final zero targets.
        if fleet is not None:
            stopped = fleet.close()
            if mission and mission.phase == 'DONE':
                if stopped:
                    print('Pizza reached. Both robots confirmed targets (0, 0).', flush=True)
                else:
                    mission.phase = 'STOP_UNCONFIRMED'
        if camera is not None:
            camera.close()
        if show_window:
            cv2.destroyAllWindows()
        save_log(rows, output/'mission_log.csv')
    return mission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--camera', help='Configured profile, e.g. thymio or amaury')
    parser.add_argument('--image', type=Path, help='Recorded image: vision and planning only; never connects robots')
    parser.add_argument('--plan-only', action='store_true', help='Use the live camera without connecting robots')
    parser.add_argument('--sample', action='store_true', help='Click cardboard before segmentation')
    parser.add_argument('--no-window', action='store_true', help='No live window; Ctrl+C stops the mission')
    args = parser.parse_args()
    if args.sample and args.no_window:
        parser.error('--sample needs an interactive window')
    run(load_config(args.config, args.camera), args.image, args.plan_only, args.sample, not args.no_window)


if __name__ == '__main__':
    main()
