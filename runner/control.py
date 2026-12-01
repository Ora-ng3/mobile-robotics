"""Persistent waypoint following; no local obstacle avoidance is implemented."""
import numpy as np
from .vision import wrap


class PathFollower:
    def __init__(self,path,config,final_heading=None):
        self.path = np.asarray(path,float)
        self.settings = config['control']
        self.final_heading = final_heading
        self.index = 0
        self.done = False

    def command(self,pose,model):
        p = self.settings
        while self.index<len(self.path)-1 and np.linalg.norm(self.path[self.index]-pose[:2])<p['waypoint_tolerance_mm']:
            self.index += 1
        error = self.path[self.index]-pose[:2]
        distance = np.linalg.norm(error)
        at_end = self.index==len(self.path)-1 and distance<p['position_tolerance_mm']
        if at_end and self.final_heading is None:
            self.done = True
            return (0,0)
        heading = self.final_heading if at_end else np.arctan2(error[1],error[0])
        angle = wrap(heading-pose[2])
        if at_end and abs(angle)<np.deg2rad(p['heading_tolerance_deg']):
            self.done = True
            return (0,0)
        omega = np.clip(p['heading_gain']*angle,-p['turn_rate_rad_s'],p['turn_rate_rad_s'])
        forward = min(p['speed_mm_s'],p['distance_gain']*distance)
        if at_end or abs(angle)>np.deg2rad(p['turn_first_deg']):
            forward = 0.
        left = forward-model.wheelbase_mm*omega/2
        right = forward+model.wheelbase_mm*omega/2
        return model.target('left',left),model.target('right',right)
