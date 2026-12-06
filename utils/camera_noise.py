"""Display and record the pizza marker centre on the floor, in the mission map frame.

From Repo: python utils/camera_noise.py
Optional: --camera amaury --camera-id 1
Place the four reference markers as for the mission. Enter a known marker-centre
X/Y position in cm, then Save. No robot connection, segmentation or motor commands.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project.camera import CameraCalibration, CameraStream, MapGeometry, detect_markers

FIELDS = ('point', 'timestamp_utc', 'reference_x_cm', 'reference_y_cm',
          'camera_x_cm', 'camera_y_cm', 'frame_age_s')


def marker_position(snapshot, geometry, marker_id, now):
    """Never return a stale position or substitute the previous visible marker."""
    if snapshot.get('error') or now-snapshot['captured'] > .5:
        return None
    corners = snapshot.get('markers', {}).get(marker_id)
    if corners is None:
        return None
    points = geometry.marker_points(corners, marker_id)
    return geometry.pixel_to_world(points.mean(axis=0))


def save_statistics(rows, csv_path):
    if len(rows) < 2:
        return None
    errors = np.array([[r['camera_x_cm']-r['reference_x_cm'],
                        r['camera_y_cm']-r['reference_y_cm']] for r in rows])
    covariance = np.cov(errors, rowvar=False, ddof=1)
    result = dict(points=len(rows), bias_cm=errors.mean(axis=0).tolist(),
                  std_xy_cm=np.sqrt(np.diag(covariance)).tolist(), covariance_cm2=covariance.tolist(),
                  pooled_axis_std_cm=float(np.sqrt(np.trace(covariance)/2)),
                  note='Residuals include reference placement error and camera/map error; floor marker height = 0 cm.')
    csv_path.with_name(csv_path.stem+'_statistics.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


class MeasurementWindow:
    def __init__(self, config, output):
        self.config, self.output = config, output
        self.geometry = self.position = self.photo = None
        self.rows = []
        self.snapshot = dict(captured=-np.inf, markers={}, error=None)
        self.closed = False
        self.root = tk.Tk()
        self.root.title('Camera position measurements - pizza marker on floor')
        self.root.geometry('1100x780')
        self.root.minsize(750, 500)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.bind('<Escape>', lambda event: self.close())
        self.root.bind('<Return>', lambda event: self.save())
        self.canvas = tk.Canvas(self.root, background='#202020', highlightthickness=0)
        self.canvas.pack(side='left', fill='both', expand=True)
        panel = ttk.Frame(self.root, padding=15, width=300)
        panel.pack(side='right', fill='y')
        self.status = tk.StringVar(value='Opening camera...')
        self.coordinates = tk.StringVar(value='X: -- cm\nY: -- cm')
        self.statistics = tk.StringVar(value='No points recorded.')
        ttk.Label(panel, text='Pizza marker centre', font=('', 14, 'bold')).pack(anchor='w')
        ttk.Label(panel, textvariable=self.coordinates, font=('', 18)).pack(anchor='w', pady=15)
        ttk.Label(panel, text='Floor height: 0 cm\nMap origin: bottom left\nX right, Y up; units: cm').pack(anchor='w')
        ttk.Separator(panel).pack(fill='x', pady=15)
        ttk.Label(panel, text='Known reference position').pack(anchor='w')
        self.entries = []
        for label in ('X [cm]', 'Y [cm]'):
            ttk.Label(panel, text=label).pack(anchor='w', pady=(8, 0))
            entry = ttk.Entry(panel, width=20)
            entry.pack(anchor='w'); self.entries.append(entry)
        self.save_button = ttk.Button(panel, text='Save point (Enter)', command=self.save, state='disabled')
        self.save_button.pack(fill='x', pady=15)
        ttk.Label(panel, textvariable=self.statistics, wraplength=260).pack(anchor='w')
        ttk.Separator(panel).pack(fill='x', pady=15)
        ttk.Label(panel, textvariable=self.status, wraplength=260).pack(anchor='w')
        ttk.Button(panel, text='Quit (Esc)', command=self.close).pack(fill='x', pady=15)
        ttk.Label(panel, text='CSV:\n'+str(output), wraplength=260).pack(anchor='w')

    def open(self):
        profile = self.config['camera']['profiles'][self.config['camera']['active']]
        self.calibration = CameraCalibration(ROOT/profile['calibration'])
        self.camera = CameraStream(profile, self.calibration, self.config['aruco_dictionary'])
        self.marker_id = self.config['markers']['pizzeria']['id']
        self.initial_image, _ = self.camera.open()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.output.open('x', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.file, fieldnames=FIELDS)
        self.writer.writeheader(); self.file.flush()
        self.output.with_suffix('.json').write_text(json.dumps(self.config, indent=2)+'\n', encoding='utf-8')
        self.refresh()

    def refresh(self):
        if self.closed:
            return
        try:
            if self.geometry is None:
                # Initial map needs only the reference markers, not the pizza marker.
                image = self.initial_image
                if image is None:
                    image, _ = self.camera.read()
                self.initial_image = None
                detected = detect_markers(image, self.config['aruco_dictionary'])
                ids = [self.config['markers'][r]['id'] for r in ('origin', 'x', 'y', 'opposite')]
                missing = [i for i in ids if i not in detected]
                if missing:
                    self.status.set(f'Waiting for boundary markers: {missing}')
                    self.draw(image)
                else:
                    self.geometry = MapGeometry.from_markers(detected, self.calibration.new_matrix,
                                                            (image.shape[1], image.shape[0]), self.config)
                    self.camera.start(self.geometry)
                    self.status.set('Map fixed. Keep the camera and reference markers in place.')
            else:
                self.snapshot = self.camera.snapshot()
                self.position = marker_position(self.snapshot, self.geometry, self.marker_id, time.monotonic())
                self.save_button.configure(state='normal' if self.position is not None else 'disabled')
                if self.position is None:
                    self.coordinates.set(f'Marker {self.marker_id}\nnot currently detected')
                else:
                    self.coordinates.set(f'X: {self.position[0]:.2f} cm\nY: {self.position[1]:.2f} cm')
                image = self.snapshot.get('image')
                if image is not None:
                    self.draw(image)
                if self.snapshot.get('error'):
                    self.status.set('Camera: '+self.snapshot['error'])
        except Exception as exc:
            self.position = None
            self.save_button.configure(state='disabled')
            self.status.set(str(exc))
        self.root.after(100, self.refresh)

    def draw(self, image):
        view = image.copy()
        if self.geometry is not None:
            for row in self.rows:
                reference = np.rint(self.geometry.world_to_pixel([row['reference_x_cm'], row['reference_y_cm']])).astype(int)
                measured = np.rint(self.geometry.world_to_pixel([row['camera_x_cm'], row['camera_y_cm']])).astype(int)
                cv2.drawMarker(view, tuple(reference), (255, 100, 0), cv2.MARKER_CROSS, 12, 2)
                cv2.circle(view, tuple(measured), 4, (0, 180, 255), -1)
            if self.position is not None:
                point = np.rint(self.geometry.world_to_pixel(self.position)).astype(int)
                cv2.circle(view, tuple(point), 8, (0, 255, 0), 2)
                cv2.putText(view, f'{self.position[0]:.2f}, {self.position[1]:.2f} cm',
                            (max(0, point[0]-90), max(20, point[1]-15)),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 2)
        width, height = max(100, self.canvas.winfo_width()), max(100, self.canvas.winfo_height())
        scale = min(width/view.shape[1], height/view.shape[0])
        size = (max(1, round(view.shape[1]*scale)), max(1, round(view.shape[0]*scale)))
        image = Image.fromarray(cv2.cvtColor(cv2.resize(view, size), cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete('all')
        self.canvas.create_image(width/2, height/2, image=self.photo, anchor='center')

    def save(self):
        if self.geometry is None:
            self.status.set('Wait until the four boundary markers establish the map.'); return
        # Use exactly the displayed snapshot, and verify its age again at the click.
        position = marker_position(self.snapshot, self.geometry, self.marker_id, time.monotonic())
        if position is None:
            self.status.set('Cannot save: no fresh pizza-marker observation.'); return
        try:
            reference = [float(entry.get().replace(',', '.')) for entry in self.entries]
            if not np.isfinite(reference).all():
                raise ValueError()
        except ValueError:
            self.status.set('Enter finite reference X and Y values in cm.'); return
        row = dict(point=len(self.rows)+1, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                   reference_x_cm=reference[0], reference_y_cm=reference[1],
                   camera_x_cm=float(position[0]), camera_y_cm=float(position[1]),
                   frame_age_s=time.monotonic()-self.snapshot['captured'])
        self.writer.writerow(row); self.file.flush(); self.rows.append(row)
        stats = save_statistics(self.rows, self.output)
        text = f'{len(self.rows)} points saved.'
        if stats:
            text += (f"\nBias X/Y: {stats['bias_cm'][0]:+.2f}, {stats['bias_cm'][1]:+.2f} cm"
                     f"\nStd X/Y: {stats['std_xy_cm'][0]:.2f}, {stats['std_xy_cm'][1]:.2f} cm")
        self.statistics.set(text)
        self.status.set(f'Saved point {len(self.rows)}. Move the marker and enter the next reference position.')
        print(f"Point {row['point']}: reference {reference}; camera {position.round(2).tolist()} cm", flush=True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if hasattr(self, 'camera'):
                self.camera.close()
        finally:
            if hasattr(self, 'file'):
                self.file.close()
            self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'project/config.json')
    parser.add_argument('--camera', help='Camera profile from config.json')
    parser.add_argument('--camera-id', type=int, help='Override the camera device index')
    parser.add_argument('--output', type=Path, help='New CSV file; defaults to project/calibrations/camera_noise')
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if args.camera:
        config['camera']['active'] = args.camera
    profile = config['camera']['profiles'][config['camera']['active']]
    if args.camera_id is not None:
        profile['index'] = args.camera_id
    # Local overrides only: the marker and displayed surface are on the floor.
    config['markers']['pizzeria']['height_cm'] = 0.
    config['map']['cardboard_height_cm'] = 0.
    config['map']['height_correction'] = True
    output = args.output or ROOT/'project/calibrations/camera_noise'/f'camera_noise_{datetime.now():%Y%m%d_%H%M%S}.csv'
    window = MeasurementWindow(config, output)
    try:
        window.open()
        window.root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        window.close()
    print('Camera measurements:', output)


if __name__ == '__main__':
    main()
