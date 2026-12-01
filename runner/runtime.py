"""Local browser dashboard and complete two-robot runtime, without obstacle avoidance."""
from collections import deque
from copy import deepcopy
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlparse
import cv2
import numpy as np
from .configuration import validate_config,camera_settings
from .robots import robot_assignments
from .vision import CameraGeometry
from .mapping import segment_land,average_disk,save_cardboard_sample,cardboard_colour_info
from .planning import plan_mission
from .localization import WheelModel,TimedEstimator
from .mission import Mission,carried_pose,carried_covariance
from .project import save_log,save_plan,planning_diagnostics
from .thymio_io import RobotFleet
from .visualization import accessibility_view



class LiveApplication:
    def __init__(self,config):
        self.config = config
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.fleet = RobotFleet(config)
        self.filters = {r:TimedEstimator(95.,config['ekf']) for r in config['robots']}
        self.models = {}
        self.scene = self.project = self.mission = None
        self.pending = deque(maxlen=30)
        self.observations = {}
        self.last_camera = {r:-np.inf for r in config['robots']}
        self.last_seen = {r:-np.inf for r in config['robots']}
        self.command_lock = threading.Lock()
        self.last_command = None
        self.planning = False
        self.plan_generation = 0
        self.message = 'Connect robots, plan the mission, then Start'
        self.running = self.starting = False
        self.start_time = 0.
        self.browser_time = time.monotonic()
        self.jpeg = None
        self.planning_jpeg = None
        self.planning_report = None
        self.mask_jpeg = self.binary_mask_jpeg = self.planning_mask_jpeg = None
        self.saturation_jpeg = None
        self.mask_time = None
        self.mask_error = None
        self.camera_restart = threading.Event()
        self.sample_image = None
        self.sample_id = 0
        self.rows = []
        self.threads = []
        self.server = None

    def start(self):
        self.camera_restart.set()
        self.server = ThreadingHTTPServer(('127.0.0.1',self.config['runtime']['port']),handler(self))
        self.server.daemon_threads = True
        for name,function in [('HTTP',self.server.serve_forever),('camera',self.camera_loop),
                              ('control',self.control_loop),('mask',self.mask_loop)]:
            thread = threading.Thread(target=function,daemon=True,name=name)
            thread.start();self.threads.append(thread)
        print(f'Open http://127.0.0.1:{self.server.server_port}',flush=True)
        return self

    def stop(self,message='Stopped'):
        with self.lock:
            self.running = self.starting = False
            self.plan_generation += 1
            self.message = message
            self.fleet.stop()

    def invalidate_plan(self):
        self.plan_generation += 1
        self.project = self.mission = None
        self.planning_jpeg = self.planning_mask_jpeg = self.planning_report = None
        self.mask_jpeg = self.binary_mask_jpeg = None
        self.saturation_jpeg = None
        self.mask_time = None

    def command(self,action,**params):
        if action=='stop':
            self.stop();return
        if action=='reset':
            self.stop('Reset: waiting for the camera; robots remain stopped')
            with self.lock:
                self.invalidate_plan()
                self.filters = {r:TimedEstimator(self.models[r].wheelbase_mm if r in self.models else 95.,self.config['ekf'])
                                for r in self.config['robots']}
                self.scene = None
                self.jpeg = None
                self.observations = {}
                self.pending.clear()
                self.last_camera = {r:-np.inf for r in self.filters}
                self.last_seen = {r:-np.inf for r in self.filters}
                self.mask_error = None
                self.sample_image = None
                self.sample_id += 1
                self.last_command = None
                rows,self.rows = self.rows,[]
                with self.fleet.lock:
                    self.fleet.resume_requested = False
                self.camera_restart.set()
            if rows:
                save_log(rows,self.config,'live_log.csv')
            return
        if action in ('sample_begin','sample_cancel','sample','set_threshold','reset_threshold'):
            with self.lock:
                if self.running or self.starting:
                    raise ValueError('Stop the mission before changing segmentation')
                if action=='sample_cancel':
                    self.sample_image = None
                    return
                if action=='sample_begin':
                    if self.scene is None:
                        raise ValueError('Wait for the camera and boundary markers first')
                    self.sample_image = self.scene['image'].copy()
                    self.sample_id += 1
                    self.message = 'Click clean cardboard in the frozen camera image'
                    return
                if action=='sample':
                    if self.sample_image is None or params.get('sample_id')!=self.sample_id:
                        raise ValueError('Sampling image expired; press Sample cardboard again')
                    x,y = float(params['x']),float(params['y'])
                    h,w = self.sample_image.shape[:2]
                    if not (np.isfinite(x) and np.isfinite(y) and 0<=x<w and 0<=y<h):
                        raise ValueError('Click inside the image')
                    radius = self.config['segmentation']['sample_radius_px']
                    sample = dict(pixel=[int(round(x)),int(round(y))],radius_px=radius,
                                  bgr=average_disk(self.sample_image,x,y,radius).tolist())
                    save_cardboard_sample(sample,self.config)
                    self.sample_image = None
                    self.message = 'Cardboard colour saved; inspect the live mask, then Plan again'
                else:
                    value = (cardboard_colour_info(self.config['segmentation'])['calculated_saturation_tolerance']
                             if action=='reset_threshold' else float(params['value']))
                    if not np.isfinite(value) or not 0<=value<=255:
                        raise ValueError('Saturation tolerance must be between 0 and 255')
                    self.config['segmentation']['saturation_tolerance'] = value
                    self.message = 'Saturation tolerance updated; inspect the mask, then Plan again'
                self.invalidate_plan()
            return
        if action=='connect':
            with self.lock:
                if self.running or self.starting:
                    raise ValueError('Stop the mission before changing robot connections')
                if self.fleet.connected:
                    self.message = 'Both robots are already connected'
                    return
            validate_config(self.config,live=True)
            self.models = {r:WheelModel.load(c['calibration']) for r,c in robot_assignments(self.config).items()}
            with self.lock:
                self.filters = {r:TimedEstimator(m.wheelbase_mm,self.config['ekf']) for r,m in self.models.items()}
            self.fleet.connect();return
        if action=='plan':
            with self.lock:
                if self.running or self.starting:
                    raise ValueError('Stop before replanning')
                if self.scene is None:
                    raise ValueError('Show all four boundary markers to initialize the camera')
                scene = dict(self.scene)
                # Keep pixels, detections and poses from the same captured frame.
                scene['observations'] = dict(self.scene['observations'])
                config = deepcopy(self.config)
                generation = self.plan_generation
                self.planning = True
                self.project = self.mission = None
                self.message = 'Planning mission…'
            try:
                terrain = segment_land(scene['top'],scene['roles'],scene['reference'],config)
                debug,report = planning_diagnostics(scene,terrain,config)
                ok,jpeg = cv2.imencode('.jpg',debug)
                mask_ok,mask_jpeg = cv2.imencode('.jpg',accessibility_view(scene,terrain,config))
                with self.lock:
                    if generation != self.plan_generation:
                        raise ValueError('Planning cancelled; plan again when ready')
                    self.planning_jpeg = jpeg.tobytes() if ok else None
                    self.planning_mask_jpeg = mask_jpeg.tobytes() if mask_ok else None
                    self.planning_report = report
                print('[Plan diagnostics]',json.dumps(report,allow_nan=False),flush=True)
                plan = plan_mission(terrain,scene['reference'],scene['observations'],config)
                project = dict(**scene,terrain=terrain,plan=plan)
                with self.lock:
                    if generation != self.plan_generation:
                        raise ValueError('Planning cancelled by Stop; plan again when ready')
                    save_plan(project,self.config)
                    self.project = project
                    self.mission = Mission(plan,self.config)
                    self.message = f'Mission planned: {plan["best"]["total_mm"]:.0f} mm total'
            except Exception:
                with self.lock:
                    if generation == self.plan_generation:
                        self.message = 'Planning failed; see command result'
                raise
            finally:
                with self.lock:
                    self.planning = False
            return
        if action=='start':
            with self.lock:
                if self.planning:
                    raise ValueError('Wait for planning to finish before starting')
                if self.sample_image is not None:
                    raise ValueError('Finish or cancel cardboard sampling before starting')
                if self.running or self.starting:
                    return
                if not self.fleet.connected or self.mission is None:
                    raise ValueError('Connect both robots and plan first')
                now = time.monotonic()
                required = self.localization_roles()
                missing = [r for r in required if not self.filters[r].initialized or now-self.last_camera[r]>1.]
                if missing:
                    raise ValueError('Show current robot markers before starting: '+', '.join(missing))
                self.fleet.resume_requested = True
                self.starting = True;self.start_time = now
                self.message = 'Waiting for robot confirmation'
            return
        if action=='confirm':
            with self.lock:
                if self.mission is None or self.mission.state not in ('BOARDING','DISEMBARKING'):
                    raise ValueError('No physical transfer is currently requested')
                if not self.running:
                    raise ValueError('Resume the mission before confirming a transfer')
                observed = self.observations.get('traveler')
                if observed is None or time.monotonic()-self.last_seen['traveler']>1.:
                    raise ValueError('Show the Traveler marker to confirm its physical transfer')
                if self.mission.state=='BOARDING':
                    target = self.filters['ferry'].ekf.x[:2]
                else:
                    target = self.project['plan']['paths']['traveler_final'][0]
                if np.linalg.norm(observed['pose'][:2]-target)>self.config['planning']['max_transfer_gap_mm']:
                    distance = np.linalg.norm(observed['pose'][:2]-target)
                    raise ValueError(f'Traveler is {distance:.0f} mm from the transfer position; '
                                     f'maximum is {self.config["planning"]["max_transfer_gap_mm"]:.0f} mm')
                if self.mission.state=='DISEMBARKING':
                    self.filters['traveler'].initialize(observed['pose'],time.monotonic(),self.camera_R())
                    self.last_camera['traveler'] = self.last_seen['traveler']
                self.mission.confirm_transfer()
            return
        raise ValueError('Unknown command')

    def camera_R(self):
        e = self.config['ekf']
        return np.diag([e['camera_xy_std_mm']**2]*2+[np.deg2rad(e['camera_heading_std_deg'])**2])

    def localization_roles(self):
        # The Traveler is stationary during operator transfer and carried in transit.
        # Require its own pose again before it drives after disembarking.
        if self.mission and self.mission.state in ('BOARDING','TRANSPORT','DISEMBARKING'):
            return ('ferry',)
        return tuple(self.filters)

    def apply_camera(self,captured,observations):
        """Called under the state lock: accept manual placement only while stopped."""
        for role,tracker in self.filters.items():
            if observations.get(role) is None:
                continue
            if not self.running and not self.starting:
                tracker.initialize(observations[role]['pose'],captured,self.camera_R())
                self.last_camera[role] = captured
            elif tracker.camera(observations[role]['pose'],self.camera_R(),captured):
                self.last_camera[role] = captured

    def camera_loop(self):
        # Reset can reopen a failed camera and rebuild its reference without restarting HTTP/TDM.
        while not self.quit.is_set():
            if not self.camera_restart.wait(.2):
                continue
            self.camera_restart.clear()
            self.camera_session()

    def camera_session(self):
        settings = camera_settings(self.config)
        camera = cv2.VideoCapture(settings['id'])
        try:
            for prop,value in zip([cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT],settings['size']):
                camera.set(prop,value)
            geometry = CameraGeometry(self.config)
            reference = None
            while not self.quit.is_set() and not self.camera_restart.is_set():
                ok,raw = camera.read();captured = time.monotonic()
                if not ok:
                    raise RuntimeError('Cannot read camera; shut down notebook kernels using it')
                image = geometry.undistort(raw)
                roles = geometry.select_roles(geometry.detect(image),image.shape)
                if reference is None:
                    if not all(r in roles for r in ('bottom_left','bottom_right','top_right','top_left')):
                        self.quit.wait(.1);continue
                    reference = geometry.reference(roles,image.shape)
                observations = geometry.poses(roles,reference)
                top = reference.warp(image)
                with self.lock:
                    if self.camera_restart.is_set():
                        continue
                    self.scene = dict(image=image,roles=roles,reference=reference,top=top,
                                      observations=observations,captured=captured)
                    self.observations = observations
                    for role in self.last_seen:
                        if observations.get(role) is not None:
                            self.last_seen[role] = captured
                    self.pending.append((captured,observations))
                self.quit.wait(self.config['runtime']['camera_period_s'])
        except Exception as exc:
            self.stop(f'Camera: {exc}')
        finally:
            camera.release()

    def control_loop(self):
        while not self.quit.is_set():
            now = time.monotonic()
            try:
                with self.lock:
                    telemetry = self.fleet.snapshot()
                    for role,tracker in self.filters.items():
                        if role in self.models:
                            q = telemetry[role]['targets']
                            fresh = now-telemetry[role]['time']<self.config['runtime']['telemetry_timeout_s']
                            tracker.predict(now,*(self.models[role].speed(wheel,target) if fresh else 0.
                                                  for wheel,target in zip(('left','right'),q)))
                    while self.pending and self.pending[0][0]<=now:
                        captured,observations = self.pending.popleft()
                        self.apply_camera(captured,observations)
                    if self.starting:
                        if all(item['time']>self.start_time and item['stop']==0 for item in telemetry.values()):
                            self.starting = False;self.running = True
                        elif now-self.start_time>4.:
                            self.stop('Robot start not confirmed; release centre buttons')
                    if self.running:
                        if (not self.fleet.connected or
                                any(now-item['time']>self.config['runtime']['telemetry_timeout_s'] or item['stop'] for item in telemetry.values())):
                            self.stop('Robot disconnected or locally stopped')
                        elif now-self.browser_time>self.config['runtime']['browser_timeout_s']:
                            self.stop('Browser disconnected')
                        elif any(now-self.last_camera[r]>self.config['ekf']['blind_limit_s'] for r in self.localization_roles()):
                            self.stop('Camera correction timeout')
                        elif any(np.sqrt(np.linalg.eigvalsh(self.filters[r].ekf.P[:2,:2]).max())>self.config['ekf']['max_position_std_mm']
                                 for r in self.localization_roles()):
                            self.stop('Position uncertainty too large')
                    if self.mission and self.mission.state=='TRANSPORT' and all(f.initialized for f in self.filters.values()):
                        ferry = self.filters['ferry'].ekf
                        offset = self.config['transfer']['carried_offset_mm_rad']
                        self.filters['traveler'].initialize(carried_pose(ferry.x,offset),now,carried_covariance(ferry.x,ferry.P,offset))
                    if self.running:
                        commands = self.mission.commands({r:f.ekf.x for r,f in self.filters.items()},self.models)
                        self.fleet.command(commands)
                        self.message = 'Mission: '+self.mission.state
                        if self.mission.state=='COMPLETE':
                            self.stop('Pizzeria reached; mission complete')
                    else:
                        self.fleet.command({r:(0,0) for r in self.filters})
                    self.render()
                    for role,f in self.filters.items():
                        if f.initialized:
                            obs = self.observations.get(role)
                            self.rows.append(dict(time_s=now,robot=role,mission_state=self.mission.state if self.mission else 'IDLE',
                                camera_x=obs['pose'][0] if obs else np.nan,camera_y=obs['pose'][1] if obs else np.nan,
                                ekf_x=f.ekf.x[0],ekf_y=f.ekf.x[1],heading=f.ekf.x[2],
                                std_x=np.sqrt(f.ekf.P[0,0]),std_y=np.sqrt(f.ekf.P[1,1]),
                                target_left=telemetry[role]['targets'][0],target_right=telemetry[role]['targets'][1]))
            except Exception as exc:
                self.stop(f'Control: {exc}')
            self.quit.wait(self.config['runtime']['control_period_s'])

    def mask_loop(self):
        """Preview segmentation independently of planning and motor control."""
        while not self.quit.is_set():
            with self.lock:
                scene = self.scene
                config = deepcopy(self.config)
                generation = self.plan_generation
            if scene is not None:
                try:
                    terrain = segment_land(scene['top'],scene['roles'],scene['reference'],config)
                    ok,jpeg = cv2.imencode('.jpg',accessibility_view(scene,terrain,config))
                    binary_ok,binary = cv2.imencode('.jpg',terrain['land'])
                    saturation = cv2.cvtColor(scene['top'],cv2.COLOR_BGR2HSV)[:,:,1]
                    saturation_ok,saturation_jpeg = cv2.imencode('.jpg',saturation)
                    with self.lock:
                        if generation != self.plan_generation:
                            continue
                        self.mask_jpeg = jpeg.tobytes() if ok else None
                        self.binary_mask_jpeg = binary.tobytes() if binary_ok else None
                        self.saturation_jpeg = saturation_jpeg.tobytes() if saturation_ok else None
                        self.mask_time = scene['captured']
                        self.mask_error = None
                except Exception as exc:
                    with self.lock:
                        self.mask_error = str(exc)
            self.quit.wait(self.config['runtime'].get('mask_period_s',.5))

    def render(self):
        if self.scene is None:
            return
        image = self.scene['top'].copy();ref=self.scene['reference']
        if self.project:
            for path in self.project['plan']['paths'].values():
                cv2.polylines(image,[np.rint(ref.to_pixels(path)).astype(int)],False,(230,180,60),2)
        for role,tracker in self.filters.items():
            if not tracker.initialized:
                continue
            x,y = np.rint(ref.to_pixels(tracker.ekf.x[:2])).astype(int)
            radius = int(np.sqrt(5.991*np.linalg.eigvalsh(tracker.ekf.P[:2,:2]).max())*ref.pixels_per_mm)
            cv2.circle(image,(x,y),min(radius,3000),(80,230,100),1)
            cv2.circle(image,(x,y),6,(80,230,100),-1)
            heading = tracker.ekf.x[2]
            tip = (int(x+30*ref.pixels_per_mm*np.cos(heading)),
                   int(y-30*ref.pixels_per_mm*np.sin(heading)))
            cv2.arrowedLine(image,(x,y),tip,(80,230,100),2)
            cv2.putText(image,role,(x+8,y-8),cv2.FONT_HERSHEY_SIMPLEX,.5,(80,230,100),1)
            obs = self.observations.get(role)
            if obs:
                pixel = tuple(np.rint(ref.to_pixels(obs['pose'][:2])).astype(int))
                cv2.circle(image,pixel,4,(30,40,240),-1)
        ok,jpeg = cv2.imencode('.jpg',image)
        if ok:
            self.jpeg = jpeg.tobytes()

    def state(self):
        with self.lock:
            self.browser_time = time.monotonic()
            return dict(message=self.message,robots=self.fleet.message,running=self.running,
                        starting=self.starting,planning=self.planning,last_command=self.last_command,
                        planning_diagnostics=self.planning_report,
                        mask_age_s=None if self.mask_time is None else self.browser_time-self.mask_time,
                        mask_error=self.mask_error,
                        colour=cardboard_colour_info(self.config['segmentation']),
                        sampling=dict(active=self.sample_image is not None,id=self.sample_id),
                        robot_names={r:c.get('name',r) for r,c in self.config['robots'].items()},
                        telemetry={r:dict(targets=list(v['targets']),stop=v['stop'],proximity=v['proximity'],
                                          age_s=None if not np.isfinite(v['time']) else self.browser_time-v['time'])
                                   for r,v in self.fleet.snapshot().items()},
                        camera_poses={r:dict(pose=v['pose'].tolist(),height_mm=v['height_mm'])
                                      for r,v in self.observations.items() if v is not None},
                        state=self.mission.state if self.mission else 'IDLE',
                        poses={r:dict(pose=f.ekf.x.tolist(),covariance=f.ekf.P.tolist(),
                                      camera_age_s=None if self.last_camera[r]==-np.inf else self.browser_time-self.last_camera[r],
                                      marker_seen_age_s=None if self.last_seen[r]==-np.inf else self.browser_time-self.last_seen[r],
                                      camera_updates_accepted=f.accepted,camera_updates_rejected=f.rejected)
                               for r,f in self.filters.items() if f.initialized})

    def close(self):
        self.stop('Application closed');self.quit.set();self.fleet.close()
        if self.server:
            self.server.shutdown();self.server.server_close()
        for thread in self.threads:
            thread.join(timeout=3)
        if self.rows:
            save_log(self.rows,self.config,'live_log.csv')


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass
        def reply(self,status,payload,kind='application/json'):
            if isinstance(payload,dict):
                payload = json.dumps(payload,allow_nan=False).encode()
            elif isinstance(payload,str):
                payload = payload.encode()
            self.send_response(status)
            self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store');self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError,ConnectionResetError):
                pass
        def do_GET(self):
            path = urlparse(self.path).path
            if path=='/':
                self.reply(200,(Path(__file__).parent/'templates'/'dashboard.html').read_text(encoding='utf-8'),'text/html; charset=utf-8')
            elif path=='/api/state':
                self.reply(200,app.state())
            elif path=='/frame.jpg' and app.jpeg:
                self.reply(200,app.jpeg,'image/jpeg')
            elif path=='/planning.jpg' and app.planning_jpeg:
                self.reply(200,app.planning_jpeg,'image/jpeg')
            elif path=='/mask.jpg' and app.mask_jpeg:
                self.reply(200,app.mask_jpeg,'image/jpeg')
            elif path=='/mask-binary.jpg' and app.binary_mask_jpeg:
                self.reply(200,app.binary_mask_jpeg,'image/jpeg')
            elif path=='/saturation.jpg' and app.saturation_jpeg:
                self.reply(200,app.saturation_jpeg,'image/jpeg')
            elif path=='/planning-mask.jpg' and app.planning_mask_jpeg:
                self.reply(200,app.planning_mask_jpeg,'image/jpeg')
            elif path=='/sample.jpg':
                with app.lock:
                    frame = app.sample_image
                if frame is None:
                    self.reply(404,{'error':'No active sampling image'})
                else:
                    ok,jpeg = cv2.imencode('.jpg',frame)
                    self.reply(200,jpeg.tobytes(),'image/jpeg') if ok else self.reply(500,{'error':'Image encoding failed'})
            else:
                self.reply(404,{'error':'Not available yet'})
        def do_POST(self):
            if self.path!='/api/command':
                self.reply(404,{'error':'Unknown endpoint'});return
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).netloc!=self.headers.get('Host'):
                self.reply(403,{'error':'Cross-origin control rejected'});return
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0<size<=16000 or self.headers.get_content_type()!='application/json':
                    raise ValueError('Expected a small JSON request')
                data = json.loads(self.rfile.read(size))
                print('[HTTP]',data['action'],flush=True)
                action = data['action']
                # Stop stays available even while a long planning request is running.
                immediate = action in ('stop','reset')
                acquired = not immediate and app.command_lock.acquire(blocking=False)
                if not immediate and not acquired:
                    raise ValueError('Another command is in progress; wait for its result')
                try:
                    app.command(action,**{k:v for k,v in data.items() if k!='action'})
                finally:
                    if acquired:
                        app.command_lock.release()
                with app.lock:
                    result = dict(action=action,ok=True,message='Accepted',time=time.time())
                    app.last_command = result
                print(f'[HTTP] {action}: accepted',flush=True)
                self.reply(200,result)
            except (ValueError,KeyError,TypeError,RuntimeError,FileNotFoundError) as exc:
                with app.lock:
                    app.last_command = dict(action=locals().get('action','request'),ok=False,
                                            message=str(exc),time=time.time())
                print(f'[HTTP] command rejected: {exc}',flush=True)
                self.reply(400,{'error':str(exc)})
            except Exception as exc:
                import traceback
                traceback.print_exc()
                with app.lock:
                    app.last_command = dict(action=locals().get('action','request'),ok=False,
                                            message=str(exc),time=time.time())
                self.reply(500,{'error':str(exc)})
    return Handler
