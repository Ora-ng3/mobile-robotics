"""Wheel models and timestamp-aware planar EKF (cm, degrees, seconds)."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from pathlib import Path


def wrap(angle_deg):
    return (angle_deg+180) % 360-180


class WheelModel:
    def __init__(self, left, right, target_range=(100,500), wheelbase_cm=9.5):
        self.coefficients = dict(left=np.asarray(left,float),right=np.asarray(right,float))
        self.target_range = np.asarray(target_range,float)
        self.wheelbase_cm = float(wheelbase_cm)
        self.targets = np.arange(0,501)
        self.lookup = {wheel:np.array([self.speed(wheel,q) for q in self.targets])
                       for wheel in self.coefficients}
        for wheel,values in self.lookup.items():
            if np.any(np.diff(values)<-1e-6):
                raise ValueError(f'{wheel} wheel calibration is not monotonic')

    @classmethod
    def load(cls,path):
        with np.load(Path(path),allow_pickle=False) as data:
            return cls(data['left_coeffs']/10, data['right_coeffs']/10, data['target_range'], float(data['wheelbase_mm'])/10)

    @classmethod
    def simulation(cls):
        return cls([0.,.032,0.],[0.,.0315,0.])

    def speed(self,wheel,target):
        magnitude = min(500.,abs(float(target)))
        low,high = self.target_range
        coeff = self.coefficients[wheel]
        # Unmeasured low speeds interpolate to standstill; high speeds clamp.
        # Reverse symmetry is an assumption, clearly shown in the report.
        value = (np.polyval(coeff,low)*magnitude/low if magnitude<low
                 else np.polyval(coeff,min(magnitude,high)))
        return float(np.sign(target)*max(0.,value))

    def target(self,wheel,speed):
        if abs(speed)<1e-6:
            return 0
        # Every target, including 200, is available.
        q = int(np.argmin(abs(self.lookup[wheel]-abs(speed))))
        return int(np.sign(speed))*q


class PoseEKF:
    """State [x_cm, y_cm, heading_deg], covariance in cm?, cm?deg and deg?."""
    def __init__(self, wheelbase, state=None, covariance=None, noise=None):
        self.b, self.noise = wheelbase, noise or {}
        self.x = np.zeros(3) if state is None else np.array(state, float)
        self.P = np.diag([.25, .25, 25.]) if covariance is None else covariance.copy()

    def predict(self, left, right, dt):
        if dt <= 0:
            return
        ds = (left+right)*dt/2
        da_deg = np.degrees((right-left)*dt/self.b)
        phi = np.deg2rad(self.x[2]+da_deg/2)
        co, si = np.cos(phi), np.sin(phi)
        radians_per_degree = np.pi/180
        F = np.eye(3)
        F[0, 2], F[1, 2] = -ds*si*radians_per_degree, ds*co*radians_per_degree
        G = np.array([[co/2+ds*si/(2*self.b), co/2-ds*si/(2*self.b)],
                      [si/2-ds*co/(2*self.b), si/2+ds*co/(2*self.b)],
                      [-180/(np.pi*self.b), 180/(np.pi*self.b)]])
        sigma = (self.noise.get('wheel_noise_floor',.3)+
                 self.noise.get('wheel_noise_fraction',.12)*np.abs([left,right]))*np.sqrt(dt)
        self.P = F@self.P@F.T+G@np.diag(sigma*sigma)@G.T
        extra_xy = self.noise.get('extra_xy_diffusion',.2)
        extra_heading = self.noise.get('extra_heading_diffusion_deg',1.)
        self.P += np.diag([extra_xy**2,extra_xy**2,extra_heading**2])*dt
        self.P = (self.P+self.P.T)/2
        self.x += [ds*co, ds*si, da_deg]
        self.x[2] = wrap(self.x[2])

    def update(self, measured, R, gate=25.):
        innovation = np.asarray(measured)-self.x
        innovation[2] = wrap(innovation[2])
        S = self.P+R
        if float(innovation@np.linalg.solve(S,innovation)) > gate:
            return False
        gain = np.linalg.solve(S.T,self.P.T).T
        self.x += gain@innovation
        self.x[2] = wrap(self.x[2])
        A = np.eye(3)-gain
        self.P = A@self.P@A.T+gain@R@gain.T
        self.P = (self.P+self.P.T)/2
        return True


@dataclass
class Prediction:
    start: float
    end: float
    left: float
    right: float
    state: np.ndarray
    covariance: np.ndarray


class TimedEstimator:
    """Rewind to capture time for a camera correction, then replay wheel predictions.

    Camera measurements arrive in order from one worker. At most three seconds of
    predictions are retained. No camera measurement is repeatedly reused as new data.
    """
    def __init__(self, wheelbase, noise=None):
        self.noise = noise
        self.ekf = PoseEKF(wheelbase,noise=noise)
        self.initialized = False
        self.time = None
        self.last_camera = None
        self.history = deque()
        self.rejected = 0
        self.accepted = 0

    def initialize(self, state, timestamp, covariance=None):
        self.ekf = PoseEKF(self.ekf.b, state, covariance, self.noise)
        self.time = self.last_camera = timestamp
        self.initialized = True
        self.history.clear()

    def predict(self, now, left, right):
        if not self.initialized or now <= self.time:
            return
        # Split long pauses so replay/prediction maintains numerical accuracy.
        while self.time < now-1e-8:
            end = min(now, self.time+.05)
            self.history.append(Prediction(self.time, end, left, right,
                                           self.ekf.x.copy(), self.ekf.P.copy()))
            self.ekf.predict(left, right, end-self.time)
            self.time = end
        while self.history and self.history[0].end < now-3.:
            self.history.popleft()

    def state_at(self, timestamp):
        """Predicted pose at image capture time, without changing the filter."""
        if not self.initialized:
            return None
        for step in self.history:
            if step.start <= timestamp <= step.end:
                replay = PoseEKF(self.ekf.b, step.state, step.covariance, self.noise)
                replay.predict(step.left, step.right, timestamp-step.start)
                return replay.x.copy()
        if abs(timestamp-self.time) < 1e-5:
            return self.ekf.x.copy()
        return None

    def camera(self, measured, covariance, timestamp):
        if not self.initialized:
            self.initialize(measured, timestamp, covariance)
            self.accepted += 1
            return True
        if timestamp <= self.last_camera or timestamp > self.time+1e-6:
            self.rejected += 1
            return False
        steps = list(self.history)
        index = next((i for i, step in enumerate(steps) if step.start <= timestamp <= step.end), None)
        if index is None:
            if abs(timestamp-self.time) < 1e-5:
                accepted = self.ekf.update(measured, covariance)
                if accepted:
                    self.last_camera = timestamp
                    self.accepted += 1
                    # Earlier snapshots must not be used to erase this correction.
                    self.history.clear()
                else:
                    self.rejected += 1
                return accepted
            self.rejected += 1
            return False
        first = steps[index]
        replay = PoseEKF(self.ekf.b, first.state, first.covariance, self.noise)
        replay.predict(first.left, first.right, timestamp-first.start)
        if not replay.update(measured, covariance):
            self.rejected += 1
            return False
        # Drop pre-correction history: later camera frames cannot predate this update.
        rebuilt = deque()
        for i, step in enumerate(steps[index:]):
            begin = timestamp if i == 0 else step.start
            if step.end > begin:
                rebuilt.append(Prediction(begin, step.end, step.left, step.right,
                                           replay.x.copy(), replay.P.copy()))
                replay.predict(step.left, step.right, step.end-begin)
        self.ekf = replay
        self.history = rebuilt
        self.last_camera = timestamp
        self.accepted += 1
        return True


DEFAULT_SETTINGS = dict(enabled=True, position_jump_cm=10., heading_jump_deg=45.,
                        stable_position_cm=2., stable_heading_deg=10.,
                        stable_duration_s=.8, minimum_frames=4, frame_gap_s=.5,
                        timeout_s=12.)


def angle_difference(a, b):
    return wrap(a-b)


class KidnappingDetector:
    """Pause on one jump; reset only after ALL required poses remain stable.

    Repeated polling of one frame never counts as additional evidence. Missing
    markers, camera gaps and movement while being carried restart stabilization.
    A single bad frame can pause motion, but cannot reset the EKF on its own.
    """
    def __init__(self, settings=None):
        self.settings = dict(DEFAULT_SETTINGS, **(settings or {}))
        self.pending = False
        self.last_capture = -np.inf
        self.samples = {}
        self.started = None
        self.roles = ()

    def observe(self, measurements, predictions, captured, now, roles):
        s = self.settings
        if self.pending and now-self.started > s['timeout_s']:
            raise RuntimeError('Kidnapping recovery timed out waiting for stable camera poses.')
        if captured <= self.last_capture or now-captured > s['frame_gap_s']:
            return self.pending
        self.last_capture = captured
        if not self.pending:
            jumps = []
            for role in roles:
                if role not in measurements or role not in predictions:
                    continue
                error = np.asarray(measurements[role])-predictions[role]
                if (np.linalg.norm(error[:2]) > s['position_jump_cm'] or
                        abs(angle_difference(error[2], 0)) > s['heading_jump_deg']):
                    jumps.append(role)
            if not jumps:
                return False
            self.pending, self.started, self.roles = True, now, tuple(roles)
            print('KIDNAPPING suspected: '+', '.join(jumps)+
                  '; stopping both robots and waiting for stable camera poses.', flush=True)
        for role in self.roles:
            if role not in measurements or not np.isfinite(measurements[role]).all():
                self.samples.pop(role, None)
                continue
            pose = np.asarray(measurements[role], float).copy()
            samples = self.samples.setdefault(role, [])
            if samples:
                anchor = samples[0][1]
                if (captured-samples[-1][0] > s['frame_gap_s'] or
                        np.linalg.norm(pose[:2]-anchor[:2]) > s['stable_position_cm'] or
                        abs(angle_difference(pose[2], anchor[2])) > s['stable_heading_deg']):
                    samples.clear()
            samples.append((captured, pose))
        return True

    def stable_poses(self, now):
        if not self.pending:
            return None
        s = self.settings
        result = {}
        for role in self.roles:
            samples = self.samples.get(role, [])
            if (len(samples) < s['minimum_frames'] or
                    samples[-1][0]-samples[0][0] < s['stable_duration_s'] or
                    now-samples[-1][0] > s['frame_gap_s']):
                return None
            poses = np.array([pose for _, pose in samples])
            angles = np.deg2rad(poses[:, 2])
            heading = np.degrees(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()))
            result[role] = np.r_[poses[:, :2].mean(axis=0), heading]
        return result

    def finish(self):
        self.pending = False
        self.samples.clear()
        self.started = None


def carried_pose(ferry_pose, offset):
    x, y, heading = ferry_pose
    forward, left, angle = offset
    co, si = np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))
    return np.array([x+forward*co-left*si, y+forward*si+left*co, wrap(heading+angle)])


def relative_pose(base, passenger):
    co, si = np.cos(np.deg2rad(base[2])), np.sin(np.deg2rad(base[2]))
    rotation = np.array([[co, -si], [si, co]])
    return np.r_[rotation.T@(passenger[:2]-base[:2]), wrap(passenger[2]-base[2])]


def ferry_from_passenger(passenger, offset):
    heading = wrap(passenger[2]-offset[2])
    co, si = np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))
    rotation = np.array([[co, -si], [si, co]])
    return np.r_[passenger[:2]-rotation@offset[:2], heading]


def carried_covariance(ferry_pose, covariance, offset):
    co, si = np.cos(np.deg2rad(ferry_pose[2])), np.sin(np.deg2rad(ferry_pose[2]))
    forward, left, _ = offset
    jacobian = np.eye(3)
    jacobian[0, 2] = (-forward*si-left*co)*np.pi/180
    jacobian[1, 2] = (forward*co-left*si)*np.pi/180
    return jacobian@covariance@jacobian.T


class Localization:
    """Two independent EKFs, or a rigid passenger/ferry relation during transport."""
    def __init__(self, models, settings, kidnapping_settings):
        self.models, self.settings = models, settings
        self.filters = {role: TimedEstimator(model.wheelbase_cm, settings) for role, model in models.items()}
        self.camera_covariance = np.diag([settings['camera_xy_std_cm']**2]*2+
                                         [settings['camera_heading_std_deg']**2])
        self.detector = KidnappingDetector(kidnapping_settings)
        self.source = 'none'
        self.last_seen = {role: -np.inf for role in models}

    def update(self, telemetry, observations, captured, now, phase, carried_offset=None):
        self.source = 'odometry'
        loaded = carried_offset is not None and phase in ('TRANSPORT', 'DOCK_DROPOFF')
        measurements = dict(observations)
        covariances = {role: self.camera_covariance for role in measurements}
        if loaded:
            measurements.pop('explorer', None)
            if 'explorer' in observations:
                measurements['ferry'] = ferry_from_passenger(observations['explorer'], carried_offset)
                # Inverse rigid transform; degree derivatives are explicit.
                theta = np.deg2rad(measurements['ferry'][2])
                dx, dy = carried_offset[:2]
                jacobian = np.eye(3)
                jacobian[0, 2] = (np.sin(theta)*dx+np.cos(theta)*dy)*np.pi/180
                jacobian[1, 2] = (-np.cos(theta)*dx+np.sin(theta)*dy)*np.pi/180
                covariances['ferry'] = jacobian@self.camera_covariance@jacobian.T+np.diag([.09, .09, 4.])
                self.source = 'passenger marker'
            elif 'ferry' in observations:
                self.source = 'ferry marker'
        elif 'ferry' in observations:
            self.source = 'ferry marker'
        for role in measurements:
            self.last_seen[role] = captured
        for role, tracker in self.filters.items():
            targets = telemetry[role]['targets']
            tracker.predict(now, self.models[role].speed('left', targets[0]),
                            self.models[role].speed('right', targets[1]))
        if self.detector.settings['enabled'] and phase in ('RENDEZVOUS', 'TRANSPORT'):
            # Covering the camera must not leave navigation waiting for a camera-
            # based reset. Keep wheel prediction and allow A* to use that estimate.
            if self.detector.pending and any(
                    now-self.last_seen[role] > self.detector.settings['frame_gap_s']
                    for role in self.detector.roles):
                print('Camera markers hidden during relocalization; continuing with the EKF estimate.', flush=True)
                self.detector.finish()
            roles = ('ferry',) if loaded else ('explorer', 'ferry')
            predictions = {role: self.filters[role].state_at(captured) for role in roles}
            predictions = {role: pose for role, pose in predictions.items() if pose is not None}
            visible = all(now-self.last_seen[role] <= self.detector.settings['frame_gap_s'] for role in roles)
            if visible and self.detector.observe(measurements, predictions, captured, now, roles):
                return
        for role, measurement in measurements.items():
            tracker = self.filters[role]
            if phase == 'CONNECTING':
                tracker.initialize(measurement, captured, covariances[role])
                tracker.predict(now, 0., 0.)
            else:
                tracker.camera(measurement, covariances[role], captured)
        if loaded:
            self.attach_passenger(carried_offset, now)

    def attach_passenger(self, offset, now):
        ferry = self.filters['ferry'].ekf
        if self.filters['ferry'].initialized:
            self.filters['explorer'].initialize(carried_pose(ferry.x, offset), now,
                                               carried_covariance(ferry.x, ferry.P, offset))

    def relocalize(self, poses, now, carried_offset=None):
        for role, pose in poses.items():
            self.filters[role].initialize(pose, now, self.camera_covariance)
        if carried_offset is not None:
            self.attach_passenger(carried_offset, now)

    @property
    def poses(self):
        return {role: tracker.ekf.x.copy() for role, tracker in self.filters.items() if tracker.initialized}


def localization_from_scene(models, config, geometry, image, timestamp):
    """Seed both EKFs from the map image so later camera loss cannot block startup."""
    localization = Localization(models, config['ekf'], config['kidnapping'])
    observations = geometry.observe(image, config['aruco_dictionary'])
    for role in models:
        localization.filters[role].initialize(observations['poses'][role], timestamp,
                                             localization.camera_covariance)
        localization.last_seen[role] = timestamp
    localization.source = 'initial map image'
    return localization
