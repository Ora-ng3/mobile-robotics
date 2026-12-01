"""Shared colour loading, dashboard calibration and reset without hardware."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock,patch
from urllib.request import Request,urlopen

import cv2
import numpy as np

from ..configuration import load_config,save_config
from ..mapping import cardboard_colour_info,colour_threshold
from ..runtime import LiveApplication,ThreadingHTTPServer,handler
from ..vision import read_image


class CalibrationControlsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.config = load_config()
        self.config['segmentation']['sample_file'] = str(Path(self.folder.name)/'colour.json')
        self.config['output_dir'] = self.folder.name
        self.app = LiveApplication(self.config)
        # Deliberately different scene and sampling-frame colours.
        self.frame = np.full((80,120,3),[70,100,140],np.uint8)
        self.app.scene = dict(image=self.frame)

    def test_frozen_sample_shared_reload_and_threshold_reset(self):
        self.app.command('sample_begin')
        identity = self.app.sample_id
        self.frame[:] = [0,0,0]
        self.app.command('sample',x=60,y=40,sample_id=identity)
        np.testing.assert_allclose(self.config['segmentation']['cardboard_bgr'],[70,100,140])
        info = cardboard_colour_info(self.config['segmentation'])
        self.assertEqual(info['saturation_tolerance'],info['calculated_saturation_tolerance'])
        config_file = save_config(self.config,Path(self.folder.name)/'config.json')
        loaded = load_config(config_file)
        self.assertEqual(loaded['segmentation']['cardboard_bgr'],[70.,100.,140.])
        self.app.command('set_threshold',value=8)
        self.assertEqual(self.config['segmentation']['saturation_tolerance'],8)
        self.app.command('reset_threshold')
        self.assertEqual(self.config['segmentation']['saturation_tolerance'],info['calculated_saturation_tolerance'])
        self.assertIsNone(self.app.mission)
        self.assertIsNone(self.app.sample_image)

    def test_invalid_sample_threshold_and_running_guard(self):
        self.app.command('sample_begin')
        with self.assertRaisesRegex(ValueError,'expired'):
            self.app.command('sample',sample_id=-1,x=10,y=10)
        with self.assertRaisesRegex(ValueError,'inside'):
            self.app.command('sample',sample_id=self.app.sample_id,x=1000,y=10)
        for value in (float('nan'),-1,256):
            with self.assertRaisesRegex(ValueError,'between'):
                self.app.command('set_threshold',value=value)
        self.app.running = True
        with self.assertRaisesRegex(ValueError,'Stop the mission'):
            self.app.command('set_threshold',value=10)

    def test_reset_clears_state_keeps_connection_colour_and_requests_camera(self):
        self.app.running = True
        self.app.fleet.connected = True
        self.app.fleet.resume_requested = True
        self.app.project = self.app.mission = object()
        self.app.filters['traveler'].initialize([100,200,0],1.)
        self.app.pending.append((1.,{}))
        self.app.observations = {'traveler':{'pose':np.zeros(3)}}
        colour = list(self.config['segmentation']['cardboard_bgr'])
        self.app.command('reset')
        self.assertFalse(self.app.running)
        self.assertTrue(self.app.fleet.connected)
        self.assertTrue(self.app.fleet.stop_requested)
        self.assertFalse(self.app.fleet.resume_requested)
        self.assertTrue(self.app.camera_restart.is_set())
        self.assertIsNone(self.app.scene)
        self.assertIsNone(self.app.mission)
        self.assertFalse(self.app.pending)
        self.assertFalse(self.app.filters['traveler'].initialized)
        self.assertEqual(self.config['segmentation']['cardboard_bgr'],colour)
        json.dumps(self.app.state(),allow_nan=False)

    def test_saturation_slider_changes_actual_segmentation_band(self):
        settings = self.config['segmentation']
        settings.update(cardboard_bgr=[70,100,140],hue_tolerance=20,value_tolerance=40)
        hsv = cv2.cvtColor(np.uint8([[[70,100,140]]]),cv2.COLOR_BGR2HSV)
        hsv[0,0,1] += 15
        image = cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        settings['saturation_tolerance'] = 3
        tight,_ = colour_threshold(image,settings['cardboard_bgr'],settings)
        settings['saturation_tolerance'] = 30
        wide,_ = colour_threshold(image,settings['cardboard_bgr'],settings)
        self.assertEqual(int(tight[0,0]),0)
        self.assertEqual(int(wide[0,0]),255)

    def test_saturation_only_ignores_hue_and_brightness(self):
        # Same saturation across very different hues and brightnesses is accepted.
        hsv=np.uint8([[[0,150,255],[60,150,255],[120,150,85],[60,30,255]]])
        image=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        mask,_=colour_threshold(image,image[0,0],{'saturation_tolerance':4})
        np.testing.assert_array_equal(mask,[[255,255,255,0]])

    def test_http_sampling_payload_and_colour_state(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler(self.app))
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        base=f'http://127.0.0.1:{server.server_port}'
        def command(action,**params):
            request=Request(base+'/api/command',data=json.dumps(dict(action=action,**params)).encode(),
                            headers={'Content-Type':'application/json'},method='POST')
            return json.load(urlopen(request))
        try:
            command('sample_begin')
            state=json.load(urlopen(base+'/api/state'))
            self.assertTrue(state['sampling']['active'])
            self.assertEqual(urlopen(base+'/sample.jpg').headers['Content-Type'],'image/jpeg')
            command('sample',x=50,y=40,sample_id=state['sampling']['id'])
            command('set_threshold',value=12)
            state=json.load(urlopen(base+'/api/state'))
            self.assertEqual(state['colour']['saturation_tolerance'],12)
            self.assertFalse(state['sampling']['active'])
            command('reset')
            self.assertIsNone(self.app.scene)
        finally:
            server.shutdown();server.server_close();worker.join(timeout=2)

    def test_notebook_capture_releases_camera_on_success_and_error(self):
        for ok in (True,False):
            capture=MagicMock()
            capture.read.return_value=(ok,self.frame if ok else None)
            with patch('runner.vision.cv2.VideoCapture',return_value=capture) as factory:
                if ok:
                    np.testing.assert_array_equal(read_image(self.config,recorded=False),self.frame)
                else:
                    with self.assertRaisesRegex(RuntimeError,'Camera unavailable'):
                        read_image(self.config,recorded=False)
                factory.assert_called_once_with(self.config['camera']['profiles'][self.config['camera']['active']]['id'])
                capture.release.assert_called_once()

    def test_failed_camera_session_can_be_opened_again_after_reset(self):
        capture=MagicMock()
        capture.read.return_value=(False,None)
        with patch('runner.runtime.cv2.VideoCapture',return_value=capture):
            self.app.camera_session()
        capture.release.assert_called_once()
        self.assertIn('Cannot read camera',self.app.message)
        self.app.command('reset')
        self.assertTrue(self.app.camera_restart.is_set())
        self.app.camera_restart.clear()  # The camera worker consumes this request.
        capture=MagicMock();capture.read.return_value=(True,self.frame)
        with patch('runner.runtime.cv2.VideoCapture',return_value=capture), \
             patch('runner.runtime.CameraGeometry') as geometry_factory:
            geometry=geometry_factory.return_value
            geometry.undistort.return_value=self.frame
            geometry.select_roles.return_value={r:{} for r in ('bottom_left','bottom_right','top_left','top_right')}
            geometry.reference.return_value.warp.return_value=self.frame
            def poses(*args):
                self.app.quit.set()
                return {}
            geometry.poses.side_effect=poses
            self.app.camera_session()
        capture.release.assert_called_once()
        self.assertIsNotNone(self.app.scene)


if __name__ == '__main__':
    unittest.main()
