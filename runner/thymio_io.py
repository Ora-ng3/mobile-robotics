"""Two-robot TDM connection. All motor writes pass through this interface."""
from pathlib import Path
import threading
import time
from .robots import robot_assignments

ROBOT_PROGRAM = Path(__file__).with_name("robot_program.py").read_text(encoding="utf-8")


class RobotFleet:
    def __init__(self,config):
        self.config = config
        self.lock = threading.RLock()
        self.quit = threading.Event()
        self.thread = None
        self.connected = False
        self.message = 'Robots disconnected'
        self.targets = {role:(0,0) for role in config['robots']}
        self.telemetry = {role:dict(targets=(0,0),stop=1,time=-float('inf'),proximity=[0]*7)
                          for role in config['robots']}
        self.resume_requested = self.stop_requested = False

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
            return {role:dict(item) for role,item in self.telemetry.items()}

    def command(self,commands):
        with self.lock:
            self.targets = dict(commands)

    def stop(self):
        with self.lock:
            self.targets = {role:(0,0) for role in self.targets}
            self.stop_requested = True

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
                        code = TDMConsole.transpile(ROBOT_PROGRAM)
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
                        for role,node in nodes.items():
                            if stop:
                                checked(await node.send_events({'navstop':[]}),'Stop')
                            if resume:
                                checked(await node.send_events({'navresume':[]}),'Resume')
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
