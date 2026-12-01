"""Mask rendering and HTTP views without camera or robot hardware."""
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.request import urlopen

import cv2
import numpy as np

from ..configuration import load_config
from ..runtime import LiveApplication, ThreadingHTTPServer, handler
from ..visualization import accessibility_view


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        for robot in self.config['robots'].values():
            robot['radius_mm'] = 20.
        self.config['planning'].update(margin_mm=5., loaded_radius_mm=35.)
        land = np.zeros((200, 400), np.uint8)
        land[:, :200] = 255
        arena = np.full_like(land, 255)
        arena[:5] = 0
        land[arena == 0] = 0
        self.terrain = dict(land=land, arena=arena)
        self.scene = dict(top=np.zeros((200, 400, 3), np.uint8), roles={},
                          observations={}, captured=time.monotonic(),
                          reference=SimpleNamespace(pixels_per_mm=1., to_pixels=np.asarray))

    def test_clearance_colours_and_outside_arena(self):
        image = accessibility_view(self.scene, self.terrain, self.config)
        np.testing.assert_array_equal(image[100, 100], [65, 185, 75])
        np.testing.assert_array_equal(image[100, 300], [220, 140, 45])
        np.testing.assert_array_equal(image[100, 198], [180, 180, 180])
        np.testing.assert_array_equal(image[100, 202], [45, 45, 45])
        np.testing.assert_array_equal(image[0, 100], [0, 0, 0])

    def test_live_mask_and_failed_plan_images_are_served(self):
        app = LiveApplication(self.config)
        app.scene = self.scene
        # Run one preview iteration; no hardware threads are started.
        with patch('runner.runtime.segment_land', return_value=self.terrain), \
             patch.object(app.quit, 'wait', side_effect=lambda _: app.quit.set()):
            app.mask_loop()
        self.assertIsNotNone(app.mask_jpeg)
        self.assertIsNone(app.mask_error)
        with patch('runner.runtime.segment_land', return_value=self.terrain), \
             patch('runner.runtime.planning_diagnostics', return_value=(self.scene['top'], {})), \
             patch('runner.runtime.plan_mission', side_effect=ValueError('No accessible destination')):
            with self.assertRaisesRegex(ValueError, 'No accessible destination'):
                app.command('plan')
        self.assertIsNotNone(app.planning_mask_jpeg)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler(app))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            base = f'http://127.0.0.1:{server.server_port}'
            for path in ('/mask.jpg', '/mask-binary.jpg', '/saturation.jpg', '/planning-mask.jpg'):
                response = urlopen(base+path)
                self.assertEqual(response.headers['Content-Type'], 'image/jpeg')
                image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, self.scene['top'].shape)
            page = urlopen(base).read().decode('utf-8')
            self.assertIn('id="view"', page)
            self.assertIn('id="mask-view"', page)
        finally:
            server.shutdown();server.server_close();worker.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
