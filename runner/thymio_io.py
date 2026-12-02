"""Two-robot TDM connection. All motor writes pass through this interface."""
from pathlib import Path
import threading
import time
from .robots import robot_assignments

ROBOT_PROGRAM = Path(__file__).with_name("robot_program.py").read_text(encoding="utf-8")


class RobotFleet:
    def __init__(self,config,robot_program=None):
        self.config = config
        self.robot_program = ROBOT_PROGRAM if robot_program is None else robot_program
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.thread = None
        self.connected = False
        self.message = 'Robots disconnected'
        self.targets = {role:(0,0) for role in config['robots']}
        self.telemetry = {role:dict(targets=(0,0),stop=1,time=-float('inf'),proximity=[0]*7)
                          for role in config['robots']}
        self.resume_requested = self.stop_requested = False
        self.dock_requests = {}
        self.dock_token = 0
        self.docking = {role:dict(token=0,stage=0,aligned=0,left_mm=0,right_mm=0,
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
            return self.dock_token

    def command(self,commands):
        with self.lock:
            self.targets = dict(commands)

    def stop(self):
        with self.lock:
            self.targets = {role:(0,0) for role in self.targets}
            self.stop_requested = True
            self.resume_requested = False
            self.dock_requests.clear()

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
                    if event=='navstatus' and len(data)==10:
                        for role,item in nodes.items():
                            if item.id_str==node.id_str:
                                with self.lock:
                                    self.telemetry[role] = dict(targets=tuple(data[:2]),stop=data[2],
                                                               proximity=list(data[3:]),time=time.monotonic())
                    elif event=='navdockstatus' and len(data)==6:
                        for role,item in nodes.items():
                            if item.id_str==node.id_str:
                                with self.lock:
                                    self.docking[role] = dict(zip(
                                        ('token','stage','aligned','left_mm','right_mm','settled'),
                                        map(int,data)))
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
                        with self.lock:
                            stop,resume = self.stop_requested,self.resume_requested
                            self.stop_requested = self.resume_requested = False
                            docking = dict(self.dock_requests)
                            self.dock_requests.clear()
                        for role,node in nodes.items():
                            if stop:
                                checked(await node.send_events({'navstop':[]}),'Stop')
                            if resume:
                                checked(await node.send_events({'navresume':[]}),'Resume')
                            if role in docking and not stop:
                                checked(await node.send_events({'navdock':docking[role]}),'Dock')
                            with self.lock:
                                targets = self.targets[role]
                            checked(await node.send_events({'navcmd':list(targets)}),'Motor command')
                        await client.sleep(.03)
                finally:
                    for node in locked:
                        node.send_send_events({'navstop':[]})
                    await client.sleep(.3)
                    client.remove_event_received_listener(receive)
                    for node in locked:
                        node.send_unlock_node(ignore_disconnected_error=True)
                    await client.sleep(.1)
        ClientAsync.run_async_program(program)

    def close(self):
        self.stop();self.quit.set()
        if self.thread:
            self.thread.join(timeout=3)
