"""Camera calibration, reference geometry and live observations.

Physical positions are centimetres; headings are anticlockwise degrees. Functions
do not display anything. Images and marker corners use OpenCV pixel coordinates.
"""
from dataclasses import dataclass
import os
import threading
import time

import cv2
import numpy as np


def detect_markers(image, dictionary='DICT_4X4_50'):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(gray)
    return {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


class CameraCalibration:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.matrix = data['camera_matrix' if 'camera_matrix' in data else 'mtx'].copy()
            self.distortion = data['distortion_matrix' if 'distortion_matrix' in data else 'dist'].copy()
            self.size = tuple(data['image_size' if 'image_size' in data else 'size'])
        self.new_matrix = None
        self.maps = None

    def undistort(self, image):
        size = (image.shape[1], image.shape[0])
        if not np.isclose(size[0]/size[1], self.size[0]/self.size[1], rtol=.01):
            raise ValueError('Capture and calibration must have the same aspect ratio.')
        if self.maps is None or self.maps[0].shape != image.shape[:2]:
            matrix = self.matrix.copy()
            matrix[0] *= size[0]/self.size[0]
            matrix[1] *= size[1]/self.size[1]
            self.new_matrix, _ = cv2.getOptimalNewCameraMatrix(matrix, self.distortion, size, 1, size)
            self.maps = cv2.initUndistortRectifyMap(matrix, self.distortion, None,
                                                 self.new_matrix, size, cv2.CV_32FC1)
        return cv2.remap(image, *self.maps, cv2.INTER_LINEAR)


def external_corners(markers, ids):
    missing = [i for i in ids if i not in markers]
    if missing:
        raise ValueError(f'Missing boundary markers: {missing}')
    centre = np.mean([markers[i].mean(axis=0) for i in ids], axis=0)
    return {i: markers[i][np.argmax(np.linalg.norm(markers[i]-centre, axis=1))] for i in ids}


def fit_reference_plane(markers, matrix, image_size, sizes_cm, pixels_per_cm=5.):
    """Fit the table using PnP corners from boundary markers only."""
    corners_3d = []
    for marker_id, corners in markers.items():
        half = sizes_cm[marker_id]/2
        square = np.float32([[-half, half, 0], [half, half, 0],
                             [half, -half, 0], [-half, -half, 0]])
        ok, rv, tv = cv2.solvePnP(square, np.float32(corners), matrix, None,
                                 flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or not np.isfinite(np.r_[rv.ravel(), tv.ravel()]).all():
            raise ValueError(f'Cannot estimate boundary marker {marker_id}.')
        rotation, _ = cv2.Rodrigues(rv)
        corners_3d.append((rotation@square.T).T+tv.ravel())
    points = np.concatenate(corners_3d)
    centre = points.mean(axis=0)
    normal = np.linalg.svd(points-centre)[2][-1]
    if normal@centre > 0:
        normal = -normal
    ex = np.array([1., 0, 0])-normal[0]*normal
    ex /= np.linalg.norm(ex)
    ey = np.cross(normal, ex)
    if ey[1] < 0:
        ey = -ey
    image_to_cm = np.linalg.inv(matrix@np.column_stack([ex, ey, centre]))
    width, height = image_size
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    metric = cv2.perspectiveTransform(corners[None], image_to_cm)[0]
    low, high = metric.min(axis=0), metric.max(axis=0)
    pixels = np.array([[pixels_per_cm, 0, -low[0]*pixels_per_cm],
                       [0, pixels_per_cm, -low[1]*pixels_per_cm], [0, 0, 1.]])
    plane = dict(matrix=np.array(matrix), normal=normal, distance_cm=float(normal@centre))
    return pixels@image_to_cm, tuple(np.ceil((high-low)*pixels_per_cm).astype(int)), plane


def height_correction(height_cm, plane):
    """Move an elevated image point onto its vertical projection on the table."""
    distance = plane['distance_cm']
    if not np.isfinite(height_cm) or not 0 <= height_cm < -distance:
        raise ValueError('Marker height must be between the table and camera.')
    matrix, normal = plane['matrix'], plane['normal']
    correction = matrix@((distance+height_cm)*np.eye(3)-height_cm*np.outer(normal, normal))@np.linalg.inv(matrix)
    return correction/correction[2, 2]


@dataclass
class MapGeometry:
    table_transform: np.ndarray
    terrain_transform: np.ndarray
    size: tuple
    pixels_per_cm: float
    plane: dict
    markers: dict
    robot_settings: dict
    correct_height: bool = True

    @classmethod
    def from_markers(cls, detected, matrix, image_size, config):
        settings, markers = config['map'], config['markers']
        ids = [markers[role]['id'] for role in ('origin', 'x', 'y', 'opposite')]
        boundary = {i: detected[i] for i in ids if i in detected}
        outer = external_corners(detected, ids)
        scale = settings['pixels_per_cm']
        transform, (width, height), plane = fit_reference_plane(
            boundary, matrix, image_size, {m['id']: m['size_cm'] for m in markers.values()}, scale)
        points = cv2.perspectiveTransform(np.float32([outer[i] for i in ids])[None], transform)[0]
        delta = points[1]-points[0]
        angle = np.degrees(np.arctan2(delta[1], delta[0]))
        rotation = cv2.getRotationMatrix2D((width/2, height/2), angle, 1.)
        co, si = abs(rotation[0, 0]), abs(rotation[0, 1])
        new_width, new_height = int(height*si+width*co), int(height*co+width*si)
        rotation[:, 2] += [(new_width-width)/2, (new_height-height)/2]
        transform = np.vstack([rotation, [0, 0, 1]])@transform
        points = cv2.perspectiveTransform(np.float32([outer[i] for i in ids])[None], transform)[0]
        margin = settings['crop_margin_cm']*scale
        low = np.maximum((points.min(axis=0)-margin).astype(int), 0)
        high = np.minimum((points.max(axis=0)+margin).astype(int), [new_width, new_height])
        size = high-low
        transform = np.array([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1]])@transform
        resize = min(1., settings['max_width_px']/size[0])
        size = tuple(np.rint(size*resize).astype(int))
        transform = np.diag([resize, resize, 1.])@transform
        enabled = settings['height_correction']
        terrain_height = settings['cardboard_height_cm'] if enabled else 0.
        terrain_transform = transform@height_correction(terrain_height, plane)
        return cls(transform, terrain_transform, size, scale*resize, plane,
                   markers, config['robots'], enabled)

    def pixel_to_world(self, points):
        origin = np.array([0., self.size[1]-1.])
        return (np.asarray(points, float)-origin)*[1., -1.]/self.pixels_per_cm

    def world_to_pixel(self, points):
        return np.array([0., self.size[1]-1.])+np.asarray(points)[..., :2]*[1., -1.]*self.pixels_per_cm

    def marker_points(self, corners, marker_id, correct_height=None):
        enabled = self.correct_height if correct_height is None else correct_height
        item = next((m for m in self.markers.values() if m['id'] == marker_id), {})
        correction = height_correction(item.get('height_cm', 0.) if enabled else 0., self.plane)
        return cv2.perspectiveTransform(np.float32(corners)[None], self.table_transform@correction)[0]

    def robot_pose(self, points_px, role):
        corners = self.pixel_to_world(points_px)
        centre = corners.mean(axis=0)
        forward = (corners[0]+corners[1])/2-centre
        settings = self.robot_settings[role]
        heading = (np.degrees(np.arctan2(forward[1], forward[0]))+
                   settings['heading_offset_deg']+180)%360-180
        direction = np.array([np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))])
        return np.r_[centre-settings['marker_forward_cm']*direction, heading]

    def observe(self, image, dictionary='DICT_4X4_50'):
        detected = detect_markers(image, dictionary)
        poses, centres = {}, {}
        for role in self.robot_settings:
            marker_id = self.markers[role]['id']
            if marker_id in detected:
                points = self.marker_points(detected[marker_id], marker_id)
                poses[role] = self.robot_pose(points, role)
                centres[role] = self.pixel_to_world(points.mean(axis=0))
        return dict(poses=poses, marker_centres=centres, markers=detected,
                    image=cv2.warpPerspective(image, self.terrain_transform, self.size))


class CameraStream:
    """One camera owner. Capture timestamps precede image processing."""
    def __init__(self, profile, calibration, dictionary='DICT_4X4_50', period_s=.1):
        self.profile, self.calibration = profile, calibration
        self.dictionary, self.period = dictionary, period_s
        self.cap = None
        self.thread = None
        self.raw_frame = None
        self.stop_event, self.lock = threading.Event(), threading.Lock()
        self.latest = dict(captured=-np.inf, poses={}, marker_centres={}, error=None, image=None)

    def open(self):
        backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(self.profile['index'], backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.profile['index']}.")
        width, height = self.profile['size']
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(self.profile['warmup_frames']):
            self.cap.read()
        return self.read()

    def read(self):
        ok, frame = self.cap.read()
        captured = time.monotonic()
        if not ok or frame is None:
            raise RuntimeError('Camera frame acquisition failed.')
        with self.lock:
            self.raw_frame = frame.copy()
        return self.calibration.undistort(frame), captured

    def raw_image(self):
        """Copy the last untouched camera frame, before lens or perspective correction."""
        with self.lock:
            return None if self.raw_frame is None else self.raw_frame.copy()

    def start(self, geometry):
        if self.thread and self.thread.is_alive():
            raise RuntimeError('Pause camera processing before changing map geometry.')
        self.stop_event.clear()
        with self.lock:
            self.latest = dict(captured=-np.inf, poses={}, marker_centres={}, error=None, image=None)
        expected_shape = self.calibration.maps[0].shape
        def run():
            while not self.stop_event.is_set():
                try:
                    image, captured = self.read()
                    if image.shape[:2] != expected_shape:
                        raise RuntimeError('Camera resolution changed; rebuild the map.')
                    result = geometry.observe(image, self.dictionary)
                    with self.lock:
                        self.latest = dict(result, captured=captured, error=None)
                except Exception as exc:
                    # Keep the last image for display; odometry continues on the laptop.
                    with self.lock:
                        self.latest['error'] = str(exc)
                self.stop_event.wait(max(.1, self.period))
        self.thread = threading.Thread(target=run, daemon=True, name='navigation-camera')
        self.thread.start()

    def snapshot(self):
        with self.lock:
            return dict(self.latest)

    def pause_processing(self):
        """Keep the camera open while replacing the map and its reference frame."""
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                raise RuntimeError('Camera processing has not stopped yet; try restart again.')

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
        if self.cap is not None and (self.thread is None or not self.thread.is_alive()):
            self.cap.release()
