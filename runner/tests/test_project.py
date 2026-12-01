"""Recorded vision/planning and live wiring tests; no physical hardware is opened."""
import json
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request,urlopen
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ..configuration import load_config,save_config,camera_settings,validate_config,ROOT
from ..robots import robot_assignments,add_thymio,load_thymios
from ..mapping import average_disk,segment_is_free,colour_threshold
from ..project import build_project,save_plan,save_log,planning_diagnostics
from ..vision import CameraGeometry,read_image
from ..localization import WheelModel,PoseEKF,TimedEstimator
from ..mission import Mission,carried_pose,carried_covariance
from ..runtime import LiveApplication,handler,ThreadingHTTPServer
from utils.export_camera_calibration import export_calibration


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.project = build_project(cls.config)

    def test_json_roles_and_camera_profiles(self):
        actual = {r:item['id'] for r,item in self.config['markers'].items()}
        self.assertEqual(actual,dict(bottom_left=0,bottom_right=1,top_left=2,top_right=3,
                                     traveler=4,ferry=5,pizzeria=6))
        self.assertNotIn('recorded_marker_roles',self.config)
        validate_config(self.config,live=True)
        for name in ('amaury','thymio'):
            c=load_config();c['camera']['active']=name
            v=CameraGeometry(c)
            self.assertEqual(v.profile,name)
            self.assertEqual(v.calibration_size,(1920,1080))
        # Selecting Thymio live must not use Thymio intrinsics on an Amaury photo.
        c=load_config();c['camera']['active']='thymio'
        self.assertIn('amaury',camera_settings(c,recorded=True)['calibration'])
        with tempfile.TemporaryDirectory() as folder:
            file=save_config(c,Path(folder)/'config.json')
            self.assertEqual(load_config(file)['marker_sizes_mm'],c['marker_sizes_mm'])

    def test_camera_array_export_exact_values_and_rejection(self):
        matrix=np.load(ROOT/'utils/mtx.npy');dist=np.load(ROOT/'utils/dist.npy')
        with np.load(ROOT/'calibrations/cameras/amaury_webcam_calib.npz') as saved:
            np.testing.assert_array_equal(saved['camera_matrix'],matrix)
            np.testing.assert_array_equal(saved['distortion_matrix'],dist)
            self.assertEqual(matrix.dtype,np.float64)
        self.assertEqual(matrix[0,0],1493.1279710868405)
        self.assertEqual(dist[0,0],0.18242747146708024)
        with tempfile.TemporaryDirectory() as folder:
            output=export_calibration(ROOT/'utils/mtx.npy',ROOT/'utils/dist.npy',Path(folder)/'camera.npz')
            with np.load(output,allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['image_size'],[1920,1080])
            invalid=Path(folder)/'bad.npy';np.save(invalid,np.zeros((2,2)))
            with self.assertRaisesRegex(ValueError,'3x3'):
                export_calibration(invalid,ROOT/'utils/dist.npy',Path(folder)/'bad.npz')

    def test_colour_disk_and_saturation(self):
        image=np.zeros((21,21,3),np.uint8);image[0,0]=255;image[10,10]=100
        yy,xx=np.ogrid[:21,:21];count=((xx-10)**2+(yy-10)**2<=100).sum()
        np.testing.assert_allclose(average_disk(image,10,10,10),100/count)
        pixels=cv2.cvtColor(np.uint8([[[179,180,180],[1,180,180],[60,180,180]]]),cv2.COLOR_HSV2BGR)
        mask,_=colour_threshold(pixels,pixels[0,0],dict(hue_tolerance=4,saturation_tolerance=8,value_tolerance=8))
        np.testing.assert_array_equal(mask,[[255,255,255]])

    def test_updated_image_has_unique_roles_and_metric_roundtrip(self):
        p=self.project;ref=p['reference']
        self.assertEqual({v['id'] for v in p['roles'].values()},set(range(7)))
        self.assertEqual(len(np.unique(p['terrain']['islands']))-1,2)
        xy=np.array([[0.,0.],[200.,300.],[800.,1200.]])
        np.testing.assert_allclose(ref.to_world(ref.to_pixels(xy)),xy,atol=1e-9)
        c=load_config();g=CameraGeometry(c);image=g.undistort(read_image(c));detections=g.detect(image)
        old=g.select_roles(detections,image.shape)['ferry']['tvec']
        g.config['marker_sizes_mm'][5]*=1.1
        new=g.select_roles(detections,image.shape)['ferry']['tvec']
        np.testing.assert_allclose(new,old*1.1,rtol=1e-5)

    def test_complete_plan_collision_checks(self):
        plan,ref=self.project['plan'],self.project['reference']
        self.assertEqual(set(plan['paths']),{'traveler_pickup','ferry_pickup','transport','traveler_final'})
        self.assertTrue(all(value==0 for value in plan['pose_adjustments_mm'].values()))
        for name,path in plan['paths'].items():
            role='loaded' if name=='transport' else ('traveler' if name.startswith('traveler') else 'ferry')
            pixels=ref.to_pixels(path)
            for a,b in zip(pixels[:-1],pixels[1:]):
                self.assertTrue(segment_is_free(a,b,plan['masks'][role]['physical']),name)

    def test_supervisor_transitions_without_simulating_physics(self):
        mission=Mission(self.project['plan'],self.config)
        models={r:WheelModel.simulation() for r in self.config['robots']}
        while mission.state!='COMPLETE':
            if mission.state in ('BOARDING','DISEMBARKING'):
                self.assertTrue(all(q==(0,0) for q in mission.commands({},models).values()))
                mission.confirm_transfer()
                continue
            poses={r:np.zeros(3) for r in models}
            for role,follower in mission.followers.items():
                follower.index=len(follower.path)-1
                poses[role]=np.r_[follower.path[-1],follower.final_heading or 0.]
            mission.commands(poses,models)
        self.assertEqual([end for _,end in mission.events],
                         ['BOARDING','TRANSPORT','DISEMBARKING','FINAL_WALK','COMPLETE'])

    def test_ekf_timing_noise_and_carried_model(self):
        a=PoseEKF(95.,noise=dict(wheel_noise_floor=1.,wheel_noise_fraction=0.))
        b=PoseEKF(95.,noise=dict(wheel_noise_floor=20.,wheel_noise_fraction=0.))
        a.predict(50,50,.1);b.predict(50,50,.1)
        self.assertGreater(np.trace(b.P),np.trace(a.P))
        f=TimedEstimator(95.,self.config['ekf']);f.initialize([0,0,0],0.);f.predict(.2,50,50)
        self.assertTrue(f.camera(np.array([4.,0.,0.]),np.diag([4.,4.,.01]),.1))
        self.assertFalse(f.camera(np.array([4.,0.,0.]),np.diag([4.,4.,.01]),.1))
        np.testing.assert_allclose(carried_pose([100,200,np.pi/2],[20,0,0]),[100,220,np.pi/2])
        self.assertGreater(carried_covariance([100,200,np.pi/2],np.diag([1.,1.,.1]),[20,0,0])[0,0],1.)
        model=WheelModel.load('calibrations/658_motor_calibration.npz')
        self.assertEqual(model.target('left',model.speed('left',200)),200)

    def test_assets_and_live_http_without_hardware(self):
        config=deepcopy(self.config)
        config['robots']['traveler']['name']='unregistered test robot'
        app=LiveApplication(config)
        server=ThreadingHTTPServer(('127.0.0.1',0),handler(app))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            page=urlopen(base).read().decode()
            self.assertEqual(page,(ROOT/'runner/templates/dashboard.html').read_text(encoding='utf-8'))
            self.assertNotIn('onclick=',page)
            self.assertIn('Confirm physical transfer',page)
            self.assertFalse(json.load(urlopen(base+'/api/state'))['running'])
            req=Request(base+'/api/command',data=b'{"action":"connect"}',headers={'Content-Type':'application/json'},method='POST')
            with self.assertRaises(HTTPError) as error:urlopen(req)
            self.assertEqual(error.exception.code,400)
            for _ in range(2):
                state=json.load(urlopen(base+'/api/state'))
                self.assertFalse(state['last_command']['ok'])
                self.assertIn('unknown Thymio name',state['last_command']['message'])
            self.assertIsNone(app.fleet.thread)
            previous=app.filters;app.fleet.connected=True;app.command('connect')
            self.assertIs(app.filters,previous)
            app.running=True
            with self.assertRaisesRegex(ValueError,'Stop the mission'):app.command('connect')
        finally:
            server.shutdown();server.server_close();thread.join(timeout=2)

    def test_stopped_reposition_and_transfer_use_marker_visibility(self):
        app=LiveApplication(self.config)
        tracker=app.filters['traveler']
        tracker.initialize([0,0,0],0.)
        tracker.predict(1.,0,0)
        observation={'traveler':dict(pose=np.array([1000.,500.,0.]))}
        app.apply_camera(1.,observation)
        np.testing.assert_allclose(tracker.ekf.x,observation['traveler']['pose'])
        # During motion the same large jump still passes through the EKF gate.
        app.running=True
        tracker.predict(2.,0,0)
        app.apply_camera(2.,{'traveler':dict(pose=np.array([0.,0.,0.]))})
        self.assertEqual(tracker.rejected,1)
        self.assertEqual(app.last_camera['traveler'],1.)
        app.mission=Mission(self.project['plan'],self.config)
        app.mission.state='BOARDING'
        app.filters['ferry'].initialize([0,0,0],time.monotonic())
        app.observations={'traveler':dict(pose=np.array([10.,0.,0.]))}
        app.last_seen['traveler']=time.monotonic()
        app.command('confirm')
        self.assertEqual(app.mission.state,'TRANSPORT')

    def test_plan_failure_cancellation_and_start_idempotence(self):
        app=LiveApplication(self.config)
        app.scene={k:self.project[k] for k in ('top','roles','reference','observations')}
        app.project=self.project;app.mission=Mission(self.project['plan'],self.config)
        with patch('runner.runtime.segment_land',return_value=self.project['terrain']), \
             patch('runner.runtime.planning_diagnostics',return_value=(self.project['top'],{})), \
             patch('runner.runtime.plan_mission',side_effect=ValueError('Missing pose for ferry')):
            with self.assertRaisesRegex(ValueError,'Missing pose'):
                app.command('plan')
        self.assertIsNone(app.mission)
        self.assertFalse(app.planning)
        self.assertIn('Planning failed',app.message)
        def stop_during_plan(*args):
            # Planning uses one frame even if a subsequent frame loses a marker.
            self.assertIn('ferry',args[2])
            app.stop()
            return self.project['plan']
        app.observations={}
        with patch('runner.runtime.segment_land',return_value=self.project['terrain']), \
             patch('runner.runtime.planning_diagnostics',return_value=(self.project['top'],{})), \
             patch('runner.runtime.plan_mission',side_effect=stop_during_plan):
            with self.assertRaisesRegex(ValueError,'cancelled by Stop'):
                app.command('plan')
        self.assertIsNone(app.mission)
        app.starting=True;app.start_time=42.
        app.command('start')
        self.assertEqual(app.start_time,42.)

    def test_planning_diagnostics_and_named_pose_error(self):
        from ..planning import plan_mission
        config=deepcopy(self.config)
        scene={key:self.project[key] for key in ('top','roles','reference','observations')}
        scene['observations']=deepcopy(scene['observations'])
        scene['observations']['ferry']['pose'][:2]=[-2000.,-2000.]
        with tempfile.TemporaryDirectory() as folder:
            config['output_dir']=folder
            image,report=planning_diagnostics(scene,self.project['terrain'],config)
            self.assertEqual(image.shape,scene['top'].shape)
            self.assertGreater(report['poses']['ferry']['nearest_free_mm'],1000.)
            self.assertTrue((Path(folder)/'planning_debug.png').is_file())
            self.assertEqual(json.loads((Path(folder)/'planning_debug.json').read_text()),report)
            with self.assertRaisesRegex(ValueError,'ferry .*needs sea'):
                plan_mission(self.project['terrain'],scene['reference'],scene['observations'],config)

    def test_exports_and_external_robot_source(self):
        from tdmclient.repl import TDMConsole
        from tdmclient.util import transpiler_events_to_register
        from ..thymio_io import ROBOT_PROGRAM
        self.assertEqual(ROBOT_PROGRAM,(ROOT/'runner/robot_program.py').read_text())
        compiled=TDMConsole.transpile(ROBOT_PROGRAM)
        self.assertIn(('navstatus',10),transpiler_events_to_register(compiled))
        with tempfile.TemporaryDirectory() as folder:
            config=load_config();config['output_dir']=folder
            self.assertEqual(json.loads(save_plan(self.project,config).read_text())['units'],'mm')
            self.assertTrue(save_log([dict(time_s=0.,robot='traveler',ekf_x=1.)],config).exists())

    def test_named_robot_assignments_and_registry(self):
        config=deepcopy(self.config)
        # Role selection is user editable; establish this test's own assignment.
        config['robots']['traveler']['name']='TP451'
        config['robots']['ferry']['name']='658'
        initial=robot_assignments(config)
        self.assertEqual(initial['traveler']['tdm_id'],'20c63a38-a097-450b-b083-fef22919dbd5')
        self.assertEqual(initial['ferry']['tdm_id'],'99585214-1d25-428e-a821-ef79b48348f7')
        config['robots']['traveler']['name']='658'
        config['robots']['ferry']['name']='TP451'
        swapped=robot_assignments(config)
        self.assertEqual(swapped['traveler'],initial['ferry'])
        self.assertEqual(swapped['ferry'],initial['traveler'])
        config['robots']['ferry']['name']='658'
        with self.assertRaisesRegex(ValueError,'different Thymio node UUIDs'):
            robot_assignments(config)
        config['robots']['ferry']['name']='unknown'
        with self.assertRaisesRegex(ValueError,'unknown Thymio name'):
            robot_assignments(config)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'robots.json'
            add_thymio('test',initial['traveler']['tdm_id'],path=path)
            self.assertEqual(load_thymios(path)['test']['id'],initial['traveler']['tdm_id'])
            with self.assertRaisesRegex(ValueError,'already registered'):
                add_thymio('other',initial['traveler']['tdm_id'],path=path)
            add_thymio('test',initial['ferry']['tdm_id'],calibration='custom.npz',path=path)
            self.assertEqual(load_thymios(path)['test']['calibration'],'custom.npz')


if __name__=='__main__':
    unittest.main()
