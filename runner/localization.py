"""Wheel models and timestamp-aware planar EKF (mm, radians, seconds)."""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np
from .vision import wrap
from .configuration import project_path


class WheelModel:
    def __init__(self, left, right, target_range=(100,500), wheelbase_mm=95.):
        self.coefficients = dict(left=np.asarray(left,float),right=np.asarray(right,float))
        self.target_range = np.asarray(target_range,float)
        self.wheelbase_mm = float(wheelbase_mm)
        self.targets = np.arange(0,501)
        self.lookup = {wheel:np.array([self.speed(wheel,q) for q in self.targets])
                       for wheel in self.coefficients}
        for wheel,values in self.lookup.items():
            if np.any(np.diff(values)<-1e-6):
                raise ValueError(f'{wheel} wheel calibration is not monotonic')

    @classmethod
    def load(cls,path):
        with np.load(project_path(path),allow_pickle=False) as data:
            return cls(data['left_coeffs'],data['right_coeffs'],data['target_range'],data['wheelbase_mm'])

    @classmethod
    def simulation(cls):
        return cls([0.,.32,0.],[0.,.315,0.])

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
    def __init__(self, wheelbase, state=None, covariance=None, noise=None):
        self.b = wheelbase
        self.noise = noise or {}
        self.x = np.zeros(3) if state is None else np.array(state, float)
        self.P = np.diag([25., 25., math.radians(5)**2]) if covariance is None else covariance.copy()

    def predict(self, left, right, dt):
        if dt <= 0:
            return
        ds, da = (left+right)*dt/2, (right-left)*dt/self.b
        phi = self.x[2]+da/2
        co, si = np.cos(phi), np.sin(phi)
        F = np.eye(3)
        F[0, 2], F[1, 2] = -ds*si, ds*co
        G = np.array([[co/2+ds*si/(2*self.b), co/2-ds*si/(2*self.b)],
                      [si/2-ds*co/(2*self.b), si/2+ds*co/(2*self.b)], [-1/self.b, 1/self.b]])
        # Model uncertainty: target-derived speeds are not wheel measurements.
        # Continuous wheel-distance diffusion [mm / sqrt(s)], scaled by sqrt(dt).
        # This prevents artificial confidence changes when the loop FPS changes.
        sigma = (self.noise.get('wheel_noise_floor',3.) +
                 self.noise.get('wheel_noise_fraction',.12)*np.abs([left,right]))*np.sqrt(dt)
        self.P = F@self.P@F.T + G@np.diag(sigma*sigma)@G.T
        extra_xy = self.noise.get('extra_xy_diffusion',2.)
        extra_heading = math.radians(self.noise.get('extra_heading_diffusion_deg',1.))
        self.P += np.diag([extra_xy**2,extra_xy**2,extra_heading**2])*dt
        self.P = (self.P+self.P.T)/2
        self.x += [ds*co, ds*si, da]
        self.x[2] = wrap(self.x[2])

    def update(self, measured, R, gate=25.):
        innovation = measured-self.x
        innovation[2] = wrap(innovation[2])
        S = self.P+R
        mahalanobis = float(innovation @ np.linalg.solve(S, innovation))
        if mahalanobis > gate:
            return False
        gain = np.linalg.solve(S.T, self.P.T).T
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

