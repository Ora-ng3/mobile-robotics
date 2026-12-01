"""Metric arena geometry and unconstrained 3D marker poses."""
from dataclasses import dataclass
import cv2
import numpy as np

from .configuration import project_path,camera_settings

BOUNDARY_ROLES = ('bottom_left', 'bottom_right', 'top_right', 'top_left')


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def square_points(size):
    h = size/2
    return np.float32([[-h,h,0], [h,h,0], [h,-h,0], [-h,-h,0]])


@dataclass
class ArenaFrame:
    origin: np.ndarray
    rotation: np.ndarray
    homography: np.ndarray
    size: tuple
    minimum: np.ndarray
    maximum: np.ndarray
    pixels_per_mm: float
    polygon: np.ndarray

    def to_pixels(self, xy):
        xy = np.asarray(xy, float)
        return np.stack(((xy[...,0]-self.minimum[0])*self.pixels_per_mm,
                         (self.maximum[1]-xy[...,1])*self.pixels_per_mm),axis=-1)

    def to_world(self, pixels):
        pixels = np.asarray(pixels, float)
        return np.stack((pixels[...,0]/self.pixels_per_mm+self.minimum[0],
                         self.maximum[1]-pixels[...,1]/self.pixels_per_mm),axis=-1)

    def warp(self, image):
        result = cv2.warpPerspective(image,self.homography,self.size)
        mask = np.zeros(result.shape[:2],np.uint8)
        cv2.fillConvexPoly(mask,np.rint(self.to_pixels(self.polygon)).astype(int),255)
        result[mask == 0] = 0
        return result


class CameraGeometry:
    def __init__(self, config, profile=None):
        self.config = config
        self.profile = profile or config['camera']['active']
        self.settings = camera_settings(config,profile=self.profile)
        self.calibration = np.load(project_path(self.settings['calibration']))
        data = self.calibration
        self.K = data['mtx'] if 'mtx' in data else data['camera_matrix']
        self.distortion = data['dist'] if 'dist' in data else data['distortion_matrix']
        self.calibration_size = tuple(data['size'] if 'size' in data else data['image_size'])
        self.new_K = None
        self.maps = None
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,config['aruco_dictionary']))
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary,parameters)

    def undistort(self, image):
        size = (image.shape[1],image.shape[0])
        if abs(size[0]/size[1]-self.calibration_size[0]/self.calibration_size[1]) > .01:
            raise ValueError('Capture and calibration aspect ratios differ')
        if self.maps is None or self.maps[0].shape != image.shape[:2]:
            matrix = self.K.copy()
            matrix[0] *= size[0]/self.calibration_size[0]
            matrix[1] *= size[1]/self.calibration_size[1]
            self.new_K,_ = cv2.getOptimalNewCameraMatrix(matrix,self.distortion,size,1,size)
            self.maps = cv2.initUndistortRectifyMap(matrix,self.distortion,None,self.new_K,size,cv2.CV_32FC1)
        return cv2.remap(image,*self.maps,cv2.INTER_LINEAR)

    def detect(self, image):
        corners,ids,_ = self.detector.detectMarkers(image)
        return [] if ids is None else [dict(id=int(i),corners=c.reshape(4,2))
                                       for i,c in zip(ids.ravel(),corners)]

    def select_roles(self, detections, image_shape):
        """Do not collapse repeated IDs into a dictionary and silently lose markers."""
        selected, used = {}, set()
        for role,item in self.config['markers'].items():
            choices = [i for i,d in enumerate(detections) if d['id']==item['id'] and i not in used]
            if not choices:
                continue
            if len(choices)>1 and 'hint' not in item:
                raise ValueError(f'Ambiguous ID {item["id"]} for {role}')
            hint = np.array(item.get('hint',[.5,.5]))*np.array(image_shape[1::-1])
            index = min(choices,key=lambda i:np.linalg.norm(detections[i]['corners'].mean(axis=0)-hint))
            used.add(index)
            size = item.get('size_mm',self.config['marker_sizes_mm'].get(item['id']))
            obj = square_points(size)
            ok,rvec,tvec = cv2.solvePnP(obj,detections[index]['corners'],self.new_K,
                                      np.zeros(5),flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok and tvec[2,0]>0:
                selected[role] = dict(**detections[index],size_mm=size,
                                      rotation=cv2.Rodrigues(rvec)[0],tvec=tvec.ravel())
        return selected

    def reference(self, roles, image_shape):
        missing = set(BOUNDARY_ROLES)-roles.keys()
        if missing:
            raise ValueError(f'Missing boundary markers: {sorted(missing)}')
        centres = np.array([roles[r]['tvec'] for r in BOUNDARY_ROLES])
        centre = centres.mean(axis=0)
        normal = np.linalg.svd(centres-centre)[2][-1]
        ex = centres[1]-centres[0]
        ex -= normal*(normal@ex)
        ex /= np.linalg.norm(ex)
        ey = np.cross(normal,ex)
        if ey@(centres[3]-centres[0]) < 0:
            normal,ey = -normal,-ey
        axes = np.column_stack((ex,ey,normal))
        outer = []
        for role,direction in zip(BOUNDARY_ROLES,[[-1,-1],[1,-1],[1,1],[-1,1]]):
            marker = roles[role]
            xyz = square_points(marker['size_mm'])@marker['rotation'].T+marker['tvec']
            planar = (xyz-centre)@axes
            outer.append(marker['corners'][np.argmax(planar[:,:2]@direction)])
        outer = np.float32(outer)
        rays = (np.linalg.inv(self.new_K)@np.c_[outer,np.ones(4)].T).T
        points = rays*((normal@centre)/(rays@normal))[:,None]
        origin = points[0]
        polygon = ((points-origin)@axes)[:,:2]
        minimum,maximum = polygon.min(axis=0),polygon.max(axis=0)
        scale = min(self.config['map']['pixels_per_mm'],
                    self.config['map']['max_width_px']/(maximum[0]-minimum[0]))
        size = tuple((np.ceil((maximum-minimum)*scale).astype(int)+1).tolist())
        destination = np.c_[(polygon[:,0]-minimum[0])*scale,(maximum[1]-polygon[:,1])*scale]
        homography = cv2.getPerspectiveTransform(outer,np.float32(destination))
        return ArenaFrame(origin,axes,homography,size,minimum,maximum,scale,polygon)

    def poses(self, roles, reference):
        result = {}
        for name in ('traveler','ferry','pizzeria'):
            if name not in roles:
                result[name] = None
                continue
            marker = roles[name]
            # Use the full PnP translation, expressed in the common arena frame.
            # No known-height constraint or ray/plane correction is applied here.
            xyz = reference.rotation.T@(marker['tvec']-reference.origin)
            forward = reference.rotation.T@marker['rotation']@np.array([0.,1.,0.])
            robot = self.config['robots'].get(name,{})
            heading = wrap(np.arctan2(forward[1],forward[0])+np.deg2rad(robot.get('heading_offset_deg',0)))
            xy = xyz[:2]-robot.get('marker_forward_mm',0)*np.array([np.cos(heading),np.sin(heading)])
            result[name] = dict(pose=np.r_[xy,heading],height_mm=float(xyz[2]))
        return result


def read_image(config, recorded=True):
    if recorded:
        image = cv2.imread(str(project_path(config['camera']['recorded_image'])))
        if image is None:
            raise FileNotFoundError(config['camera']['recorded_image'])
        return image
    settings = camera_settings(config)
    camera = cv2.VideoCapture(settings['id'])
    try:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH,settings['size'][0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT,settings['size'][1])
        ok,image = camera.read()
        if not ok:
            raise RuntimeError('Camera unavailable; shut down notebook kernels using it')
        return image
    finally:
        camera.release()


def annotate_roles(image, roles):
    result = image.copy()
    for role,item in roles.items():
        corners = np.rint(item['corners']).astype(int)
        cv2.polylines(result,[corners],True,(30,230,80),2)
        cv2.putText(result,f'{role}: {item["id"]}',tuple(corners.mean(axis=0).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,220),2)
    return result
