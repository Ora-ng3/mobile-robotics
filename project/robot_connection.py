"""Two-robot TDM connection. All motor writes pass through this interface."""
from pathlib import Path
import threading
import time
import json
from uuid import UUID

DOCK_RETRY_S = .3
COMMAND_PERIOD_S = .1
STOP_RETRY_S = .2


def robot_stop_description(status):
    """Decode the robot's latched cause, independently of its current button state."""
    code = status.get('stop', 0)
    reasons = {0: 'running', 1: 'centre-button stop (latched)',
               2: 'communication timeout: no motor-command event received for 2 s',
               3: 'STOP requested by the laptop', 4: 'waiting for startup reset'}
    reason = reasons.get(code, f'unknown local stop code {code}')
    age = status.get('command_age_s')
    return (f"{reason} [stop={code}, centre={status.get('centre_pressed')}, "
            f"command_age_s={age if age is not None else 'unavailable'}]")


def robot_assignments(config):
    """Resolve friendly robot names through the shared UUID registry."""
    root = Path(config['_project_dir'])
    registry = json.loads((root/config['robot_registry']).read_text(encoding='utf-8'))
    assignments = {}
    for role, settings in config['robots'].items():
        name = settings['name']
        if name not in registry:
            raise ValueError(f'{role}: unknown robot {name!r}; available: {list(registry)}')
        item = registry[name]
        default_file = Path(config['motor_calibration_dir'])/f'{name}_motor_calibration.npz'
        calibration = root/item.get('calibration', default_file)
        assignments[role] = dict(name=name, tdm_id=str(UUID(item['id'])), calibration=calibration)
    if len({item['tdm_id'] for item in assignments.values()}) != len(assignments):
        raise ValueError('Each robot role must use a different node UUID.')
    return assignments


def register_robot(registry_path, name, node_id, calibration=None):
    """Add a robot without connecting to it. Keep names suitable for calibration filenames."""
    if not name.strip() or any(c in name for c in '<>:"/\\|?*'):
        raise ValueError('Choose a robot name suitable for a filename.')
    path = Path(registry_path)
    registry = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    identity = str(UUID(node_id))
    if any(other != name and item['id'] == identity for other, item in registry.items()):
        raise ValueError('This UUID already belongs to another registered robot.')
    registry[name] = dict(registry.get(name, {}), id=identity)
    if calibration is not None:
        registry[name]['calibration'] = str(calibration)
    path.write_text(json.dumps(registry, indent=2)+'\n', encoding='utf-8')
    return registry[name]


class StartupHandshake:
    """Reset old stop latches only at startup, after both buttons are released."""
    def __init__(self, roles, settings):
        self.roles, self.settings = set(roles), settings
        self.acknowledged = set()
        self.requested = self.released_since = None
        self.last_request = -float('inf')
        self.position_checked = False

    def poll(self, fleet, telemetry, now):
        pressed = [role for role, s in telemetry.items() if s.get('centre_pressed') == 1]
        if pressed:
            if self.requested is not None:
                raise RuntimeError('Centre pressed during startup; stopping.')
            self.released_since = None
            return False
        if self.released_since is None:
            self.released_since = now
        if now-self.released_since < self.settings['start_release_s']:
            return False
        if self.requested is None:
            self.requested = now
        for role, status in telemetry.items():
            if role in self.acknowledged and status['stop'] != 0:
                raise RuntimeError(f'{role}: stopped after acknowledging startup.')
            if status['time'] > self.requested and status['stop'] == 0:
                if role not in self.acknowledged:
                    print(f'{role}: start acknowledged', flush=True)
                self.acknowledged.add(role)
        pending = self.roles-self.acknowledged
        if not pending:
            with fleet.lock:
                fleet.resume_roles.clear()
                fleet.resume_requested = False
            return True
        if now-self.requested > self.settings['start_ack_timeout_s']:
            details = {role: telemetry[role]['stop'] for role in pending}
            raise RuntimeError(f'Start reset not acknowledged: {details}')
        if now-self.last_request >= self.settings['start_retry_s']:
            fleet.request_resume(pending)
            self.last_request = now
            print('Requesting start reset:', ', '.join(sorted(pending)), flush=True)
        return False


class RobotFleet:
    def __init__(self,config,robot_program):
        self.config = config
        self.robot_program = robot_program
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.stop_confirmed = threading.Event()
        self.stop_started = None
        self.stop_sent_at = {}
        self.stop_acknowledged = set()
        self.thread = None
        self.connected = False
        self.message = 'Robots disconnected'
        self.targets = {role:(0,0) for role in config['robots']}
        self.telemetry = {role:dict(targets=(0,0),stop=1,time=-float('inf'),proximity=[0]*7,
                                   centre_pressed=None, command_age_s=None)
                          for role in config['robots']}
        self.resume_requested = self.stop_requested = False
        self.resume_roles = set()
        self.dock_requests = {}
        self.dock_queued_at = {}
        self.dock_sent_at = {}
        self.dock_token = 0
        self.docking = {role:dict(token=0,stage=0,aligned=0,left_cm=0.,right_cm=0.,
                                 settled=0,time=-float('inf')) for role in config['robots']}

    def set_message(self,message):
        with self.lock:
            self.message = message
        print(message,flush=True)

    def connect(self):
        if self.thread and self.thread.is_alive():
            return
        self.quit.clear()
        self.thread = threading.Thread(target=self.run,daemon=True,name='TDM robots')
        self.thread.start()

    def snapshot(self):
        with self.lock:
            return {role:dict(item,docking=dict(self.docking[role]))
                    for role,item in self.telemetry.items()}

    def start_docking(self,role,parameters):
        """Queue a local rear-sensor approach; its token identifies the trial."""
        with self.lock:
            self.dock_token = self.dock_token % 32766 + 1
            self.targets[role] = (0,0)
            self.dock_requests[role] = [self.dock_token,*map(int,parameters)]
            self.dock_queued_at[role] = time.monotonic()
            self.dock_sent_at.pop(role,None)
            return self.dock_token

    def _docking_to_send(self,now):
        """Retain requests until robot telemetry acknowledges their token."""
        result = {}
        with self.lock:
            for role,request in list(self.dock_requests.items()):
                status = self.docking[role]
                if status['token']==request[0] and status['time']>=self.dock_queued_at[role]:
                    print(f'{role}: docking request {request[0]} acknowledged '
                          f'(stage {status["stage"]})',flush=True)
                    del self.dock_requests[role]
                    self.dock_queued_at.pop(role,None)
                    self.dock_sent_at.pop(role,None)
                elif now-self.dock_sent_at.get(role,-float('inf'))>=DOCK_RETRY_S:
                    retry = role in self.dock_sent_at
                    self.dock_sent_at[role] = now
                    result[role] = list(request)
                    print(f'{role}: {"retrying" if retry else "sending"} docking request '
                          f'{request[0]}',flush=True)
        return result

    def command(self,commands):
        with self.lock:
            if self.stop_started is None:
                self.targets = dict(commands)

    def _send_commands(self, nodes, skip=()):
        """Stream to every robot without waiting for per-node TDM replies.

        Motor commands are refreshed every 100 ms. Robot telemetry confirms their
        reception through command_age_s; a slow reply from one node must never
        prevent the other node's heartbeat. Setup operations remain checked.
        """
        with self.lock:
            if self.stop_started is not None:
                return
            targets = dict(self.targets)
        for role, node in nodes.items():
            if role not in skip:
                node.send_send_events({'navcmd': list(targets[role])})

    def request_resume(self,roles):
        """Explicit startup request for selected robots; never retried during a mission."""
        with self.lock:
            if self.stop_started is None:
                self.resume_roles.update(roles)

    def stop(self):
        with self.lock:
            if self.stop_started is None:
                self.stop_started = time.monotonic()
            self.targets = {role:(0,0) for role in self.targets}
            self.stop_requested = True
            self.resume_requested = False
            self.resume_roles.clear()
            self.dock_requests.clear()
            self.dock_queued_at.clear()
            self.dock_sent_at.clear()

    def reset_for_restart(self):
        """Allow a new startup handshake without uploading the robot program again."""
        with self.lock:
            if not self.connected or not self.stop_confirmed.is_set():
                raise RuntimeError('Wait for both robots to confirm STOP before restarting.')
            if any(s.get('centre_pressed') == 1 for s in self.telemetry.values()):
                raise RuntimeError('Release both centre buttons before restarting.')
            self.targets = {role: (0, 0) for role in self.targets}
            self.stop_requested = self.resume_requested = False
            self.resume_roles.clear()
            self.stop_started = None
            self.stop_sent_at.clear()
            self.stop_acknowledged.clear()
            self.stop_confirmed.clear()

    def _send_stops(self, nodes, now):
        """Retry STOP until fresh robot telemetry confirms a latch and zero targets."""
        with self.lock:
            if self.stop_started is None:
                return
            for role, node in nodes.items():
                status = self.telemetry[role]
                acknowledged = (status['time'] > self.stop_started
                                and status['stop'] in (1, 3)
                                and tuple(status['targets']) == (0, 0))
                if acknowledged:
                    if role not in self.stop_acknowledged:
                        print(f'{role}: STOP confirmed, motor targets (0, 0).', flush=True)
                    self.stop_acknowledged.add(role)
                elif now-self.stop_sent_at.get(role, -float('inf')) >= STOP_RETRY_S:
                    node.send_send_events({'navstop': []})
                    self.stop_sent_at[role] = now
            if set(self.config['robots']).issubset(self.stop_acknowledged):
                self.stop_confirmed.set()

    def run(self):
        try:
            self._run()
        except Exception as exc:
            self.set_message(f'Robot connection failed: {exc}')
        finally:
            self.connected = False

    def _run(self):
        assignments = robot_assignments(self.config)
        from tdmclient import ClientAsync,NodeLockError
        from tdmclient.repl import TDMConsole
        from tdmclient.util import transpiler_events_to_register

        def checked(result,label):
            if result is not None:
                raise RuntimeError(f'{label}: {result}')

        async def program():
            with ClientAsync() as client:
                nodes,locked = {},[]

                def receive(node,event,data):
                    if event=='navstatus' and len(data) in (10,11,12):
                        for role,item in nodes.items():
                            if item.id_str==node.id_str:
                                with self.lock:
                                    self.telemetry[role] = dict(targets=tuple(data[:2]),stop=data[2],
                                                               proximity=list(data[3:10]),time=time.monotonic(),
                                                               centre_pressed=data[10] if len(data)>=11 else None,
                                                               command_age_s=data[11]/10 if len(data)>=12 else None)
                    elif event=='navdockstatus' and len(data)==6:
                        for role,item in nodes.items():
                            if item.id_str==node.id_str:
                                with self.lock:
                                    self.docking[role] = dict(zip(
                                        ('token','stage','aligned','left_cm','right_cm','settled'),
                                        map(int,data)))
                                    self.docking[role]['left_cm'] /= 10
                                    self.docking[role]['right_cm'] /= 10
                                    self.docking[role]['time'] = time.monotonic()

                client.add_event_received_listener(receive)
                try:
                    self.set_message('Connecting to TDM…')
                    await client.wait_for_node(timeout=8)
                    # Multiple dongles may announce their nodes at different times.
                    deadline = time.monotonic()+8
                    wanted = {item['tdm_id'] for item in assignments.values()}
                    while not wanted.issubset({n.id_str for n in client.nodes}):
                        if time.monotonic()>=deadline or self.quit.is_set():
                            break
                        await client.sleep(.1)
                    for role,settings in assignments.items():
                        identity = settings['tdm_id']
                        matches = [n for n in client.nodes if identity == n.id_str]
                        if len(matches)!=1:
                            raise ValueError(f'{role} ({settings["name"]}): node UUID {identity} not found; discovered '
                                             f'{[(n.id_str,n.props.get("name")) for n in client.nodes]}')
                        self.set_message(f'Connecting {role}: {settings["name"]} ({identity})')
                        node = nodes[role] = matches[0]
                        try:
                            await node.lock()
                        except NodeLockError as exc:
                            raise RuntimeError(f'{role} is locked by another client; stop its notebook TDM client') from exc
                        locked.append(node)
                        code = TDMConsole.transpile(self.robot_program)
                        checked(await node.register_events(transpiler_events_to_register(code)),'Events')
                        checked(await node.compile(code.get_output()),'Compile')
                        checked(await node.watch(events=True),'Watch')
                        checked(await node.run(),'Run')
                    deadline = time.monotonic()+4
                    while any(item['time']<deadline-4 for item in self.snapshot().values()):
                        if time.monotonic()>deadline:
                            raise RuntimeError('Robot startup telemetry missing')
                        await client.sleep(.03)
                    self.connected = True
                    self.set_message('Both robots connected and stopped')
                    while not self.quit.is_set():
                        if self.stop_started is not None:
                            self._send_stops(nodes, time.monotonic())
                            await client.sleep(COMMAND_PERIOD_S)
                            continue
                        with self.lock:
                            stop,resume = self.stop_requested,self.resume_requested
                            self.stop_requested = self.resume_requested = False
                            resume_roles = set(self.resume_roles)
                            self.resume_roles.clear()
                            if resume:
                                resume_roles.update(nodes)
                        docking = {} if stop else self._docking_to_send(time.monotonic())
                        skip_commands = set()
                        for role,node in nodes.items():
                            if stop:
                                node.send_send_events({'navstop':[]})
                                skip_commands.add(role)
                                continue
                            if role in resume_roles:
                                node.send_send_events({'navresume':[]})
                                skip_commands.add(role)
                                # Give this event its own transmission cycle.
                                continue
                            if role in docking and not stop:
                                node.send_send_events({'navdock':docking[role]})
                                skip_commands.add(role)
                                # Do not follow the request immediately with another event
                                # to this robot. navdock itself refreshes its heartbeat.
                                continue
                        self._send_commands(nodes, skip_commands)
                        await client.sleep(COMMAND_PERIOD_S)
                finally:
                    # Also cover errors/interruptions inside the communication worker.
                    self.stop()
                    available = {role: node for role, node in nodes.items() if node in locked}
                    deadline = time.monotonic()+3.
                    while available and not self.stop_confirmed.is_set():
                        self._send_stops(available, time.monotonic())
                        if self.stop_confirmed.is_set() or time.monotonic() >= deadline:
                            break
                        await client.sleep(COMMAND_PERIOD_S)
                    client.remove_event_received_listener(receive)
                    for node in locked:
                        node.send_unlock_node(ignore_disconnected_error=True)
                    await client.sleep(.1)
        ClientAsync.run_async_program(program)

    def close(self, timeout=8.):
        self.stop()
        if self.thread and self.thread.is_alive():
            print('Stopping robots; waiting for zero-target confirmation...', flush=True)
            # Keep the sender and telemetry listener alive until STOP is acknowledged.
            self.stop_confirmed.wait(timeout=timeout)
        self.quit.set()
        if self.thread:
            self.thread.join(timeout=3)
        confirmed = self.stop_confirmed.is_set()
        if not confirmed:
            print('WARNING: STOP delivery not confirmed for every robot. '
                  'Use the centre button if a robot is still moving.', flush=True)
        return confirmed
