"""Test the notebook's own functions, without executing its hardware cells."""
import ast
from heapq import heappop, heappush
from itertools import combinations
import json
import csv
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

import cv2
import numpy as np

from ..configuration import ROOT
from ..control import PathFollower
from ..localization import WheelModel, TimedEstimator
from ..mission import carried_pose, carried_covariance


def notebook_functions(scope):
    report = json.loads((ROOT/'camera_navigation_complet.ipynb').read_text(encoding='utf-8'))
    names = {'pose_marker_cm', 'point_is_free', 'segment_is_free', 'inflated_mask',
             'heuristic', 'connect_nodes', 'graph_search', 'docking_candidate',
             'unique_nodes', 'complete_mission', 'map_to_ekf', 'ekf_to_map',
             'coast_heading', 'make_follower', 'followers_for', 'change_state',
             'mission_commands', 'required_robots', 'confirm_transfer',
             'update_estimates', 'safety_error', 'run_project', 'draw_navigation', 'save_navigation_log', 'project_start'}
    for cell in report['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), 'notebook', 'exec'), scope)
    return scope


class NotebookMissionTests(unittest.TestCase):
    def setUp(self):
        config = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
        config['planning']['max_pose_snap_mm'] = 35.
        self.s = notebook_functions(dict(np=np, cv2=cv2, combinations=combinations,
            heappop=heappop, heappush=heappush, SHARED_CONFIG=config, control_config=config,
            noise=config['ekf'], PathFollower=PathFollower, TimedEstimator=TimedEstimator, carried_pose=carried_pose,
            carried_covariance=carried_covariance, USE_CAMERA=False,
            ROLE_CONFIG={'explorer':dict(marker_forward_mm=20., heading_offset_deg=0.),
                         'ferry':dict(marker_forward_mm=35., heading_offset_deg=0.)},
            ROBOT_IDS={'explorer':4,'ferry':5}, RADII_CM={'explorer':5.,'ferry':5.},
            TRANSPORT_RADIUS_CM=6., MARGIN_CM=2., DOCK_CLEARANCE_CM=3., WAITING_EXTRA_CM=5.,
            MAX_TRANSFER_GAP_CM=50., px_per_cm=1., scale=1., width=220,height=120,
            START_SNAP_MAX_CM=10.,
            MARKERS={'pizzeria':{'id':6}}, camera_covariance=np.diag([64.,64.,.01])))
        self.s['models']={r:WheelModel.simulation() for r in self.s['ROBOT_IDS']}

    def scene(self):
        s = self.s
        land = np.zeros((120,220),np.uint8)
        land[20:100,10:70]=255;land[20:100,150:210]=255
        s['land_mask']=land
        s['blocked_masks']={r:s['inflated_mask'](land if r=='ferry' else 255-land,7.)
                            for r in s['ROBOT_IDS']}
        s['hard_masks']={r:s['inflated_mask'](land if r=='ferry' else 255-land,5.)
                         for r in s['ROBOT_IDS']}
        s['radii']={'explorer':5,'ferry':5}
        pickup=s['docking_candidate'](np.array([70.,60.]),np.array([1.,0.]))
        landing=s['docking_candidate'](np.array([150.,60.]),np.array([-1.,0.]))
        self.assertIsNotNone(pickup);self.assertIsNotNone(landing)
        s['candidates']=[pickup,landing]
        s['STARTS_FULL']={'explorer':[40.,60.],'ferry':[90.,60.]}
        s['GRAPH_STARTS_PX']={r:np.array(p) for r,p in s['STARTS_FULL'].items()}
        s['markers_on_map']={6:np.float32([[175,55],[185,55],[185,65],[175,65]])}
        s['graphs']={}
        for robot in s['ROBOT_IDS']:
            nodes=np.vstack([s['STARTS_FULL'][robot],pickup['waiting'][robot],landing['waiting'][robot]])
            adjacency,_=s['connect_nodes'](nodes,s['blocked_masks'][robot])
            s['graphs'][robot]=dict(nodes=nodes,adjacency=adjacency)
        routes={r:dict(full_path=np.vstack([s['STARTS_FULL'][r],pickup['waiting'][r],pickup['docking'][r]]),cost=30.)
                for r in s['ROBOT_IDS']}
        s['reachable']=[dict(**pickup,routes=routes,score=60.)]
        plan=s['complete_mission']()
        s['best_meeting']=plan['pickup'];s['landing']=plan['landing']
        s['mission_paths_cm']={
            'explorer_pickup':routes['explorer']['full_path'],
            'ferry_pickup':routes['ferry']['full_path'],
            'transport':plan['crossing'],'final_walk':plan['walk']}
        return plan

    def test_complete_plan_on_two_islands_and_configured_clearance(self):
        plan=self.scene();s=self.s
        self.assertGreater(plan['landing']['docking']['explorer'][0],150)
        self.assertLess(plan['landing']['docking']['ferry'][0],150)
        np.testing.assert_array_equal(plan['walk'][-1],[180,60])
        loaded=s['inflated_mask'](s['land_mask'],6.)
        for a,b in zip(plan['crossing'][:-1],plan['crossing'][1:]):
            self.assertTrue(s['segment_is_free'](a,b,loaded))
        self.assertEqual(plan['pickup']['docking']['ferry'][0],79)
        self.assertEqual(plan['pickup']['waiting']['ferry'][0],84)

    def test_heading_marker_offset_and_frame_roundtrip(self):
        s=self.s
        points=np.array([[40.,40.],[60.,40.],[60.,60.],[40.,60.]])
        pose=s['pose_marker_cm'](points,'explorer',1.)
        np.testing.assert_allclose(pose[:2],[50.,52.])
        self.assertAlmostEqual(pose[2],-np.pi/2)
        np.testing.assert_allclose(s['ekf_to_map'](s['map_to_ekf'](pose)),pose)
        # Facing upward in the image is positive pi/2 for the physical EKF.
        self.assertAlmostEqual(s['map_to_ekf'](pose)[2],np.pi/2)

    def test_start_projection_is_limited_and_keeps_original_island(self):
        self.scene();s=self.s
        mask=s['blocked_masks']['explorer']
        original=np.array([12.,60.])  # On land but inside the inflated border.
        projected,distance=s['project_start'](original,mask,'explorer')
        np.testing.assert_array_equal(original,[12.,60.])
        self.assertGreater(distance,0.)
        self.assertLessEqual(distance,10.)
        self.assertTrue(s['point_is_free'](projected,mask))
        self.assertLess(projected[0],70)
        with self.assertRaisesRegex(ValueError,'tolerance'):
            s['project_start'](np.array([-20.,60.]),mask,'explorer')
        # A second island must not become the fallback if this island is erased.
        blocked=mask.copy();blocked[:,:100]=255
        with self.assertRaisesRegex(ValueError,'aucun centre autorise'):
            s['project_start'](original,blocked,'explorer')
        # Small parallax just outside the cardboard boundary can also project inward.
        projected,distance=s['project_start'](np.array([8.,60.]),mask,'explorer')
        self.assertTrue(s['point_is_free'](projected,mask))
        self.assertLessEqual(distance,10.)

    def test_supervisor_completes_all_stages_and_carried_prediction(self):
        self.scene();s=self.s
        filters={r:TimedEstimator(95.,s['noise']) for r in s['ROBOT_IDS']}
        mission=dict(state='RENDEZ_VOUS',followers=s['followers_for']('RENDEZ_VOUS'))
        def arrive():
            for robot,follower in mission['followers'].items():
                filters[robot].initialize(np.r_[follower.path[-1],follower.final_heading or 0.],1.)
                follower.index=len(follower.path)-1
            commands=s['mission_commands'](mission,filters)
            self.assertTrue(all(v==(0,0) for v in commands.values()))
        arrive();self.assertEqual(mission['state'],'EMBARQUEMENT')
        raw={'explorer':s['ekf_to_map'](filters['ferry'].ekf.x)}
        s['confirm_transfer'](mission,filters,raw,{'explorer':1.},1.)
        self.assertEqual(mission['state'],'TRANSPORT')
        telemetry={r:dict(targets=(100,100),time=1.1,stop=0) for r in filters}
        s['update_estimates'](filters,telemetry,{},1.,1.1,'TRANSPORT',True)
        np.testing.assert_allclose(filters['explorer'].ekf.x,filters['ferry'].ekf.x)
        arrive();self.assertEqual(mission['state'],'DEBARQUEMENT')
        raw={'explorer':np.r_[s['mission_paths_cm']['final_walk'][0],0.]}
        s['confirm_transfer'](mission,filters,raw,{'explorer':1.},1.)
        self.assertEqual(mission['state'],'MARCHE_FINALE')
        arrive();self.assertEqual(mission['state'],'TERMINE')

    def test_stale_transfer_and_recorded_run_rejected(self):
        self.scene();s=self.s
        filters={r:TimedEstimator(95.,s['noise']) for r in s['ROBOT_IDS']}
        for f in filters.values():f.initialize([0,0,0],0.)
        mission=dict(state='EMBARQUEMENT',followers={})
        with self.assertRaisesRegex(ValueError,'Montrer le marqueur'):
            s['confirm_transfer'](mission,filters,{'explorer':np.zeros(3)},{'explorer':0.},3.)
        with self.assertRaisesRegex(ValueError,'USE_CAMERA'):
            s['run_project']()

    def test_live_loop_start_stop_and_cleanup_with_fake_hardware(self):
        self.scene();s=self.s
        fleet=MagicMock()
        fleet.connected=True;fleet.message='Both robots connected and stopped'
        fleet.lock=threading.RLock()
        fleet.snapshot.side_effect=lambda:{r:dict(targets=(0,0),time=time.monotonic(),stop=0) for r in s['ROBOT_IDS']}
        def camera(shared,lock,stop_event):
            with lock:
                shared.update(captured=time.monotonic(),image=s['image_bgr'],
                    observations={r:np.r_[s['STARTS_FULL'][r],0.] for r in s['ROBOT_IDS']})
        class InlineThread:
            def __init__(self,target,args,daemon):self.target,self.args=target,args
            def start(self):self.target(*self.args)
            def join(self,timeout):pass
        s.update(USE_CAMERA=True,time=time,csv=csv,PERIODE_PRINT_S=1.,
                 image_bgr=np.zeros((120,220,3),np.uint8),ROBOT_NAMES={'explorer':'test1','ferry':'test2'},
                 RobotFleet=lambda config:fleet,camera_worker=camera,
                 threading=SimpleNamespace(Lock=threading.Lock,Event=threading.Event,Thread=InlineThread))
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(cv2,'namedWindow'),patch.object(cv2,'resizeWindow'), \
             patch.object(cv2,'imshow'),patch.object(cv2,'destroyAllWindows'), \
             patch.object(cv2,'getWindowProperty',return_value=1), \
             patch.object(cv2,'waitKey',side_effect=[ord('s'),-1,ord(' '),ord('q')]):
            s['PROJECT_DIR']=Path(folder)
            s['run_project']()
        self.assertTrue(any(any(q!=(0,0) for q in call.args[0].values()) for call in fleet.command.call_args_list))
        self.assertTrue(all(q==(0,0) for q in fleet.command.call_args_list[-1].args[0].values()))
        fleet.close.assert_called_once()
        self.assertGreaterEqual(fleet.stop.call_count,2)

    def test_safety_checks_local_stop_old_camera_and_uncertainty(self):
        self.scene();s=self.s
        filters={r:TimedEstimator(95.,s['noise']) for r in s['ROBOT_IDS']}
        for f in filters.values():f.initialize([0,0,0],20.)
        telemetry={r:dict(targets=(0,0),time=20.,stop=0) for r in filters}
        fleet=SimpleNamespace(connected=True)
        self.assertIsNone(s['safety_error'](fleet,telemetry,filters,'RENDEZ_VOUS',20.))
        telemetry['explorer']['stop']=1
        self.assertIn('Arret local',s['safety_error'](fleet,telemetry,filters,'RENDEZ_VOUS',20.))
        telemetry['explorer']['stop']=0
        filters['explorer'].last_camera=0.
        self.assertIn('camera',s['safety_error'](fleet,telemetry,filters,'RENDEZ_VOUS',20.))
        filters['explorer'].last_camera=20.
        filters['explorer'].ekf.P=np.diag([1e8,1e8,.01])
        self.assertIn('Incertitude',s['safety_error'](fleet,telemetry,filters,'RENDEZ_VOUS',20.))


if __name__=='__main__':
    unittest.main()
