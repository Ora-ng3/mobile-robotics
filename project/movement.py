"""Waypoint following and sensor-only Exercise 3 ANN avoidance (cm, degrees)."""
import numpy as np
if __package__:
    from .ekf import wrap
    from .path_planning import replan_path
else:
    from ekf import wrap
    from path_planning import replan_path


class PathFollower:
    def __init__(self, points_cm, settings, heading_deg=None, reverse=False, transfer=False):
        points = np.asarray(points_cm, float).reshape(-1, 2)
        if not len(points):
            raise ValueError('A path needs at least one point.')
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1)>1e-6]
        self.points = points[keep]
        self.settings, self.heading = settings, heading_deg
        self.reverse, self.transfer = reverse, transfer
        self.index, self.at_goal, self.done = 0, False, False

    @classmethod
    def from_pixels(cls, points_px, geometry, settings, **kwargs):
        return cls(geometry.pixel_to_world(points_px), settings, **kwargs)

    def command(self, pose, model):
        if self.done:
            return (0, 0)
        s = self.settings
        tolerance = s['transfer_position_tolerance_cm'] if self.transfer else s['position_tolerance_cm']
        while (self.index < len(self.points)-1 and
               np.linalg.norm(self.points[self.index]-pose[:2]) < s['waypoint_tolerance_cm']):
            self.index += 1
        error = self.points[self.index]-pose[:2]
        distance = np.linalg.norm(error)
        if self.index == len(self.points)-1 and distance <= tolerance:
            self.at_goal = True
        if self.at_goal:
            if self.heading is None:
                self.done = True
                return (0, 0)
            angle = wrap(self.heading-pose[2])
            if abs(angle) <= s['heading_tolerance_deg']:
                self.done = True
                return (0, 0)
            velocity = 0.
        else:
            desired = np.degrees(np.arctan2(error[1], error[0]))+(180 if self.reverse else 0)
            angle = wrap(desired-pose[2])
            speed = s['transfer_speed_cm_s'] if self.transfer else s['speed_cm_s']
            velocity = min(speed,s['distance_gain']*distance)*(-1 if self.reverse else 1)
            if abs(angle) > s['turn_first_deg']:
                velocity = 0.
        omega = np.clip(s['heading_gain']*angle,-s['turn_rate_deg_s'],s['turn_rate_deg_s'])
        return motor_targets(velocity, omega, model)


def motor_targets(velocity_cm_s, omega_deg_s, model):
    half_difference = model.wheelbase_cm*np.deg2rad(omega_deg_s)/2
    return (model.target('left',velocity_cm_s-half_difference),
            model.target('right',velocity_cm_s+half_difference))


def outward_heading(port):
    normal = port['normal']
    return float(np.degrees(np.arctan2(-normal[1],normal[0])))


DEFAULT_SETTINGS = dict(
    enabled=True, roles=['ferry'],
    trigger_raw=1800, clear_raw=500,
    sensor_scale=200.,
    weights_left=[40., 20., -20., -20., -40., 30., -10.],
    weights_right=[-40., -20., -20., 20., 40., -10., 30.],
    ann_gain_cm_s=.012, ann_bias_cm_s=3., ann_limit_cm_s=5.,
    ann_turn_bias_cm_s=1.8, ann_memory=0., sample_period_s=.1,
    clear_time_s=1., clear_distance_cm=18., timeout_s=45.,
    goal_exclusion_cm=10.,
    obstacle_gap_cm=6., obstacle_radius_cm=5., obstacle_memory_s=60.,
    obstacle_nodes=16, obstacle_node_margin_cm=1.5,
)


class LocalAvoidance:
    """Exercise 3 ANN: seven scaled sensor inputs and two linear motor neurons.

    The same weights as the reactive-control exercise are used. Forward bias,
    bounded outputs and a latched tie-breaking bias adapt it to a navigation
    mission. Optional recurrence is the exercise's memory extension (off by default).
    No map, global goal or wall-distance estimate enters the neuron calculation.
    """

    def __init__(self, settings=None):
        self.settings = dict(DEFAULT_SETTINGS, **(settings or {}))
        s = self.settings
        self.weights = np.array([s['weights_left'], s['weights_right']], float)
        if self.weights.shape != (2, 7) or not np.isfinite(self.weights).all():
            raise ValueError('ANN weights must be two lists of seven finite values.')
        if not 0 <= s['clear_raw'] < s['trigger_raw']:
            raise ValueError('Avoidance needs clear_raw < trigger_raw for hysteresis.')
        if not 0 <= s['ann_memory'] < 1:
            raise ValueError('ann_memory must be between zero (included) and one (excluded).')
        positive = ['sensor_scale', 'ann_gain_cm_s', 'ann_bias_cm_s', 'ann_limit_cm_s',
                    'sample_period_s', 'clear_time_s', 'clear_distance_cm', 'timeout_s']
        if any(not np.isfinite(s[key]) or s[key] <= 0 for key in positive):
            raise ValueError('ANN scales, speeds and clearance/time limits must be positive and finite.')
        self.reset()

    def reset(self):
        self.state = 'GLOBAL'
        self.started = None
        self.clear_since = None
        self.clear_position = None
        self.last_sample = None
        self.side = 0
        self.output = np.zeros(2)

    @property
    def active(self):
        return self.state != 'GLOBAL'

    def wheel_speeds(self, proximity, side=1, previous=None):
        """Compute the two neuron outputs in cm/s; no robot connection is needed."""
        s = self.settings
        raw = np.asarray(proximity, float)
        if raw.shape != (7,) or not np.isfinite(raw).all() or np.any(raw < 0):
            raise ValueError('ANN avoidance requires seven finite, nonnegative proximity readings.')
        x = raw / s['sensor_scale']
        y = s['ann_bias_cm_s'] + s['ann_gain_cm_s'] * (self.weights @ x)
        # Equal frontal excitation would make both course neurons reverse identically.
        # Keep the chosen turn direction until this frontal symmetry is broken.
        left, right = raw[0]+raw[1], raw[3]+raw[4]
        if raw[2] > s['trigger_raw'] and abs(left-right) <= .1*max(raw[:5]):
            y += side*s['ann_turn_bias_cm_s']*np.array([1., -1.])
        if previous is not None:
            y += s['ann_memory']*np.asarray(previous)
        return np.clip(y, -s['ann_limit_cm_s'], s['ann_limit_cm_s'])

    def step(self, proximity, pose, now, forward_requested=True, wheelbase_cm=9.5):
        """Return (forward speed, turn rate in degrees/s, finished), or None for global following."""
        s = self.settings
        raw = np.asarray(proximity, float)
        if raw.shape != (7,) or not np.isfinite(raw).all() or np.any(raw < 0):
            raise ValueError('ANN avoidance requires seven finite, nonnegative proximity readings.')
        if not self.active:
            if not forward_requested or max(raw[:5]) <= s['trigger_raw']:
                return None
            self.started = now
            self.side = 1 if raw[0]+raw[1] >= raw[3]+raw[4] else -1
            self.state = 'ANN'
        if now-self.started > s['timeout_s']:
            raise RuntimeError('ANN avoidance timed out; stopping instead of resuming a blocked path.')

        # Both front and rear must be clear before the body-clearance movement begins.
        if max(raw) >= s['clear_raw']:
            self.state = 'ANN'
            self.clear_since = None
        else:
            if self.clear_since is None:
                self.clear_since = now
                self.clear_position = np.asarray(pose[:2], float).copy()
                self.clear_heading = float(pose[2])
            self.state = 'CLEARANCE'
            direction = np.array([np.cos(np.deg2rad(self.clear_heading)), np.sin(np.deg2rad(self.clear_heading))])
            progress = (np.asarray(pose[:2])-self.clear_position) @ direction
            if now-self.clear_since >= s['clear_time_s'] and progress >= s['clear_distance_cm']:
                self.reset()
                return 0., 0., True

        # The course evaluates the network at 10 Hz. Do not apply memory multiple
        # times merely because the laptop's control loop runs more frequently.
        if self.last_sample is None or now-self.last_sample >= s['sample_period_s']-1e-9:
            self.output = self.wheel_speeds(raw, self.side, self.output)
            self.last_sample = now
        left, right = self.output
        return float((left+right)/2), float(np.degrees((right-left)/wheelbase_cm)), False


def estimated_obstacle(pose, proximity, robot_radius_cm, settings, now, domain, island=None):
    """Approximate footprint, since raw proximity is not a calibrated range sensor.

    Bearing and assumed gap are only used to keep A* from immediately returning
    through the avoided object. Local motion still reacts to measured proximity.
    """
    bearings = np.deg2rad([45., 20., 0., -20., -45.])
    sensor = int(np.argmax(np.asarray(proximity)[:5]))
    angle = np.deg2rad(pose[2])+bearings[sensor]
    centre = np.asarray(pose[:2])+(
        robot_radius_cm+settings['obstacle_gap_cm']+settings['obstacle_radius_cm']
    )*np.array([np.cos(angle), np.sin(angle)])
    return dict(centre_cm=centre, radius_cm=settings['obstacle_radius_cm'],
                expires=now+settings['obstacle_memory_s'], domain=domain, island=island)



class NavigationController:
    """Path following, sensor-only avoidance and recovery A*; no robot I/O."""
    def __init__(self, config, geometry, network, models):
        self.config, self.geometry, self.network, self.models = config, geometry, network, models
        self.obstacles, self.replans = [], {}
        self.reset()

    def reset(self):
        self.followers, self.local_nav, self.replan_pending, self.replanned_paths = {}, {}, {}, {}
        self.mission_replan_requested = False

    def path(self, pixels, heading=None, reverse=False, transfer=False):
        return PathFollower.from_pixels(pixels, self.geometry, self.config['control'],
                                        heading_deg=heading, reverse=reverse, transfer=transfer)

    def replan_follower(self, role, pose, now):
        follower = self.followers[role]
        domain = 'sea' if role == 'ferry' else 'land'
        island = None if domain == 'sea' else self.network.passenger_island
        self.obstacles[:] = [o for o in self.obstacles if o['expires'] > now]
        pixels = replan_path(self.network, self.geometry, pose,
                             self.geometry.world_to_pixel(follower.points[-1]), domain, island,
                             self.obstacles, self.config['avoidance'])
        replacement = self.path(pixels, follower.heading, follower.reverse, follower.transfer)
        return replacement, pixels

    def retry_replan(self, role, pose, now):
        pending = self.replan_pending.setdefault(role, {})
        if now < pending.get('retry_at', -np.inf):
            return (0, 0)
        pending['retry_at'] = now+1.
        try:
            replacement, pixels = self.replan_follower(role, pose, now)
        except ValueError as exc:
            if now-pending.get('warn_at', -np.inf) >= 5.:
                print(f'WARNING: {role} A* waiting: {exc}; retrying without ending the mission.', flush=True)
                pending['warn_at'] = now
            return (0, 0)
        self.followers[role], self.replanned_paths[role] = replacement, pixels
        self.replan_pending.pop(role, None)
        self.replans[role] = self.replans.get(role, 0)+1
        print(f'{role}: A* recovery {self.replans[role]}, {len(pixels)} points.', flush=True)
        return (0, 0)

    def follow(self, phase, role, pose, status, now):
        follower = self.followers[role]
        if role in self.replan_pending:
            if phase in ('RENDEZVOUS', 'TRANSPORT'):
                self.mission_replan_requested = True
                return (0, 0)
            return self.retry_replan(role, pose, now)
        settings = self.config['avoidance']
        nav = self.local_nav.setdefault(role, LocalAvoidance(settings))
        enabled = (settings['enabled'] and role in settings['roles'] and
                   phase in ('RENDEZVOUS', 'TRANSPORT', 'FINAL_WALK') and
                   not follower.transfer and not follower.done and not follower.at_goal)
        if not enabled:
            nav.reset()
            return follower.command(pose, self.models[role])
        command = (0, 0) if nav.active else follower.command(pose, self.models[role])
        proximity = status.get('proximity')
        if not nav.active and (follower.at_goal or proximity is None or
                np.linalg.norm(follower.points[-1]-pose[:2]) < settings['goal_exclusion_cm']):
            return command
        if proximity is None:
            print(f'WARNING: {role}: missing proximity telemetry; holding during avoidance.', flush=True)
            return (0, 0)
        before = nav.state
        result = nav.step(proximity, pose, now, forward_requested=sum(command)>0,
                          wheelbase_cm=self.models[role].wheelbase_cm)
        if result is None:
            return command
        if before == 'GLOBAL':
            self.obstacles.append(estimated_obstacle(pose, proximity,
                self.config['planning']['robot_radius_cm'], settings, now, 'sea'))
        if nav.state != before:
            print(f'{role}: local navigation {before} -> {nav.state}', flush=True)
        velocity, omega_deg_s, finished = result
        if finished:
            if phase in ('RENDEZVOUS', 'TRANSPORT'):
                # Port choice affects both robots and the remaining mission.
                # Ask the supervisor to replace all affected paths together.
                self.mission_replan_requested = True
                print('Obstacle cleared; requesting new mission ports and routes.', flush=True)
                return (0, 0)
            return self.retry_replan(role, pose, now)
        return motor_targets(velocity, omega_deg_s, self.models[role])
