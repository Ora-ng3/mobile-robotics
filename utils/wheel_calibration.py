"""Measure forward wheel response, using the robot buttons and a 2000 mm course.

Run from Repo: python utils/wheel_calibration.py
Place the robot at the start, press RIGHT to drive, and CENTRE at the finish.
Enter lateral deviation in mm: positive RIGHT, negative LEFT, viewed from the start.
The 2000 mm measurement is forward displacement, not distance along a curved track.
Requires numpy, tdmclient and a running Thymio Device Manager.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import re
import threading
import time

import numpy as np


TARGETS = (500, 400, 300, 200, 100)
FORWARD_MM = 2000.
WHEELBASE_MM = 95.
TICK_SECONDS = .01
FIELDS = ('target', 'elapsed_ticks', 'duration_s', 'forward_mm', 'deviation_mm')


async def input_while_connected(client, prompt):
    """Read the terminal without suspending TDM message processing."""
    finished = threading.Event()
    result = []

    def read():
        try:
            result.append(input(prompt))
        except BaseException as exc:
            result.append(exc)
        finally:
            finished.set()

    threading.Thread(target=read, daemon=True).start()
    while not finished.is_set():
        await client.sleep(.02)
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def majority_inliers(deviations):
    """Keep zero deviations and the majority sign; reject only the opposite sign.

    Zero is neutral. A tie between positive and negative counts has no majority,
    so report it instead of silently choosing which measurements to reject.
    """
    deviations = np.asarray(deviations, float)
    if not np.all(np.isfinite(deviations)):
        raise ValueError('Deviations must be finite')
    positive, negative = np.count_nonzero(deviations > 0), np.count_nonzero(deviations < 0)
    if positive == negative and positive:
        raise ValueError('No majority deviation direction (equal positive and negative counts)')
    sign = int(np.sign(positive-negative))
    return ((deviations*sign >= 0) if sign else np.ones(deviations.shape, bool)), sign


def fit_calibration(measurements, wheelbase_mm=WHEELBASE_MM):
    """Fit v(target) = a*target**2 + b*target + c for each wheel, in mm/s."""
    target = np.array([m['target'] for m in measurements], float)
    duration = np.array([m['duration_s'] for m in measurements], float)
    forward = np.array([m['forward_mm'] for m in measurements], float)
    deviation = np.array([m['deviation_mm'] for m in measurements], float)
    if (not np.all(np.isfinite([target, duration, forward, deviation]))
            or np.any(duration <= 0) or np.any(forward <= 0) or wheelbase_mm <= 0):
        raise ValueError('Measurements must be finite, with positive duration, forward distance and wheelbase')
    keep, sign = majority_inliers(deviation)
    if len(np.unique(target[keep])) < 3:
        raise ValueError('At least three distinct retained targets are needed for a quadratic fit')
    # Positive deviation is rightward: the left wheel travels farther.
    angle = 2*np.arctan2(deviation, forward)
    arc = np.hypot(deviation, forward)/np.sinc(angle/(2*np.pi))
    left = (arc + wheelbase_mm*angle/2)/duration
    right = (arc - wheelbase_mm*angle/2)/duration
    return dict(left_coeffs=np.polyfit(target[keep], left[keep], 2),
                right_coeffs=np.polyfit(target[keep], right[keep], 2),
                wheelbase_mm=wheelbase_mm, targets=target, used_for_fit=keep,
                majority_deviation_sign=sign, left_speed_mm_s=left,
                right_speed_mm_s=right, deviation_mm=deviation,
                target_range=np.array([target[keep].min(), target[keep].max()]))


def save_raw(path, measurements):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(measurements)


def save_results(output_dir, robot_name, measurements):
    output_dir = Path(output_dir)
    motor_dir, raw_dir = output_dir/'motors', output_dir/'raw'
    motor_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r'[^\w.-]+', '_', robot_name).strip('._') or 'robot'
    raw_path = raw_dir/f'{safe_name}_motor_raw.csv'
    save_raw(raw_path, measurements)  # Preserve all data even if fitting fails.
    print(f'Raw measurements: {raw_path}', flush=True)
    model = fit_calibration(measurements)
    model_path = motor_dir/f'{safe_name}_motor_calibration.npz'
    np.savez(model_path, **model, robot_name=robot_name, tick_seconds=TICK_SECONDS,
             forward_mm=FORWARD_MM, speed_units='mm/s', coefficient_order='a,b,c',
             deviation_convention='positive right, negative left',
             raw_csv='../raw/'+raw_path.name)
    print('\nTarget  Deviation [mm]  Included in fit')
    for row, included in zip(measurements, model['used_for_fit']):
        print(f"{row['target']:6d} {row['deviation_mm']:15.1f}  {'yes' if included else 'NO (opposite deviation)'}")
    print('\nCoefficients [a, b, c], v(q) = a*q² + b*q + c [mm/s]')
    print('Left: ', model['left_coeffs'])
    print('Right:', model['right_coeffs'])
    print(f'Calibration: {model_path}')
    print('These fits describe forward targets; target zero means stopped. Reverse response was not measured.')
    return raw_path, model_path


# Timing and button handling run locally, so PC/communication latency does not
# determine the measured duration. Trials stop locally on CENTRE or the time limit.
ROBOT_PROGRAM = '''
motor_left_target = 0
motor_right_target = 0
timer_period[0] = 10
target = 0
elapsed_ticks = 0
limit_ticks = 18000
stage = 0
report_ticks = 0

@onevent
def calprepare(speed, maximum_ticks):
    global target, elapsed_ticks, limit_ticks, stage
    global motor_left_target, motor_right_target
    motor_left_target = 0
    motor_right_target = 0
    if 1 <= speed <= 500 and 1 <= maximum_ticks <= 30000:
        target = speed
        limit_ticks = maximum_ticks
        elapsed_ticks = 0
        stage = 1

@onevent
def calstop():
    global stage, motor_left_target, motor_right_target
    stage = 0
    motor_left_target = 0
    motor_right_target = 0

@onevent
def button_right():
    global button_right, stage, elapsed_ticks, motor_left_target, motor_right_target
    if button_right == 1 and button_center == 0 and stage == 1:
        elapsed_ticks = 0
        stage = 2
        motor_left_target = target
        motor_right_target = target

@onevent
def button_center():
    global button_center, stage, motor_left_target, motor_right_target
    if button_center == 1:
        if stage == 2:
            stage = 3
        else:
            stage = 0
        motor_left_target = 0
        motor_right_target = 0

@onevent
def timer0():
    global elapsed_ticks, stage, report_ticks, motor_left_target, motor_right_target
    if stage == 2:
        elapsed_ticks += 1
        if elapsed_ticks >= limit_ticks:
            stage = 4
    if stage != 2:
        motor_left_target = 0
        motor_right_target = 0
    report_ticks += 1
    if report_ticks >= 10:
        report_ticks = 0
        emit('calstatus', target, elapsed_ticks, stage, motor_left_target, motor_right_target)
'''


def collect_measurements(measurements, robot_id=None, trial_timeout=180):
    from tdmclient import ClientAsync, NodeLockError
    from tdmclient.repl import TDMConsole
    from tdmclient.util import transpiler_events_to_register

    def checked(result, action):
        if result is not None:
            raise RuntimeError(f'{action}: {result}')

    async def program():
        with ClientAsync() as client:
            node, locked, listening = None, False, False
            latest = None

            def receive(source, name, values):
                nonlocal latest
                if name == 'calstatus' and len(values) == 5:
                    latest = tuple(map(int, values))

            async def wait_status(target=None):
                nonlocal latest
                began, announced = time.monotonic(), None
                prepared = False
                while True:
                    await client.sleep(.02)
                    if target is None and latest is None and time.monotonic()-began > 3:
                        raise RuntimeError('Calibration startup telemetry missing')
                    if target is not None and not prepared and time.monotonic()-began > 5:
                        raise RuntimeError(
                            f'Robot did not confirm preparation for target {target}; '
                            'check the TDM connection. Completed measurements will be saved.')
                    if latest is None:
                        continue
                    speed, ticks, stage, _, _ = latest
                    if target is None:
                        return latest  # Proves the newly run robot program is emitting.
                    if speed != target:
                        continue
                    prepared = True
                    if stage != announced:
                        if stage == 1:
                            print('Place the robot at the start. Press RIGHT to start; CENTRE at 2000 mm.', flush=True)
                        elif stage == 2:
                            print('Running. Press CENTRE when forward displacement reaches 2000 mm.', flush=True)
                        announced = stage
                    if stage == 3:
                        if ticks <= 0:
                            raise RuntimeError('Trial duration is zero; repeat the calibration')
                        return latest
                    if stage in (0, 4):
                        reason = {0:'Trial cancelled', 4:'Trial time limit reached'}[stage]
                        raise RuntimeError(reason)

            try:
                print('Connecting to TDM…', flush=True)
                node = await client.wait_for_node(timeout=8, node_id=robot_id)
                if node is None:
                    raise RuntimeError('No robot found; start TDM and check --robot-id')
                await client.sleep(.3)
                if robot_id is None and len(client.nodes) != 1:
                    raise RuntimeError('Several robots found; select one with --robot-id')
                try:
                    await node.lock()
                except NodeLockError as exc:
                    raise RuntimeError('Robot busy: run await tdmclient.notebook.stop() in its notebook, or shut down that kernel') from exc
                locked = True
                compiled = TDMConsole.transpile(ROBOT_PROGRAM)
                checked(await node.register_events(transpiler_events_to_register(compiled)), 'Register')
                checked(await node.compile(compiled.get_output()), 'Compile')
                node.add_event_received_listener(receive)
                listening = True
                checked(await node.watch(events=True), 'Watch')
                checked(await node.run(), 'Run')
                await wait_status()
                print(f"Connected: {node.props.get('name', node.id_str)} ({node.id_str})", flush=True)
                for speed in TARGETS:
                    print(f'\nTrial {len(measurements)+1}/{len(TARGETS)} — both targets {speed}', flush=True)
                    latest = None
                    print('Preparing trial; waiting for robot confirmation...', flush=True)
                    # calstatus confirms that the robot handled this command.
                    # Avoid an unbounded wait for a separate protocol acknowledgement.
                    node.send_send_events({'calprepare': [speed, int(trial_timeout/TICK_SECONDS)]})
                    _, ticks, _, _, _ = await wait_status(speed)
                    print(f'Stopped: {ticks} ticks = {ticks*TICK_SECONDS:.2f} s', flush=True)
                    # Keep receiving status messages while the user measures deviation.
                    while True:
                        try:
                            deviation = float(await input_while_connected(
                                client, 'Deviation [mm], positive RIGHT / negative LEFT: '))
                            if not np.isfinite(deviation):
                                raise ValueError()
                            break
                        except ValueError:
                            print('Enter a finite number, for example 120 or -80.')
                    measurements.append(dict(target=speed, elapsed_ticks=ticks,
                                             duration_s=ticks*TICK_SECONDS,
                                             forward_mm=FORWARD_MM, deviation_mm=deviation))
            finally:
                if locked:
                    try:
                        node.send_send_events({'calstop': []})
                        await client.sleep(.7)
                    finally:
                        if listening:
                            node.remove_event_received_listener(receive)
                        node.send_unlock_node(ignore_disconnected_error=True)
                        await client.sleep(.1)

    ClientAsync.run_async_program(program)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot-id', help='TDM node UUID, needed if more than one robot is connected')
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parents[1]/'navigation'/'calibrations',
                        help='Calibration directory; writes motors/*.npz and raw/*.csv')
    parser.add_argument('--trial-timeout', type=int, default=180, choices=range(1,301), metavar='1..300')
    args = parser.parse_args(argv)
    rows = []
    print('Targets: 100, 200, 300, 400, 500. Forward displacement: 2000 mm. Wheel spacing: 95 mm.')
    print('Place the robot before each run. RIGHT starts; CENTRE stops locally. Ctrl+C aborts.')
    try:
        collect_measurements(rows, args.robot_id, args.trial_timeout)
        robot_name = ''
        while not robot_name:
            robot_name = input('\nRobot name or ID for the saved files: ').strip()
        save_results(args.output_dir, robot_name, rows)
    except (KeyboardInterrupt, Exception) as exc:
        print(f'\nCalibration stopped: {exc or type(exc).__name__}', flush=True)
        if rows:
            raw_dir = args.output_dir/'raw'
            raw_dir.mkdir(parents=True, exist_ok=True)
            partial = raw_dir/f'incomplete_{datetime.now():%Y%m%d_%H%M%S_%f}_raw.csv'
            save_raw(partial, rows)
            print(f'Completed measurements preserved: {partial}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
