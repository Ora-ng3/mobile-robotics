"""Measure endpoint repeatability and fit the existing EKF process-noise model.

From Repo: python utils/odometry_noise.py
Default: TP451, 5 trials at each of 7/9/11 cm/s, 10 seconds per trial.
Use --speeds 3 5 7 9 for a different set of speeds.
Measure the axle centre: x right [cm], y forward [cm], heading change CCW [deg].
Requires numpy, scipy, matplotlib, tdmclient and a running Thymio Device Manager.
No camera is used. --analyse CSV reanalyses saved measurements without a robot.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from project.ekf import PoseEKF, WheelModel, wrap
from utils.wheel_calibration import input_while_connected

PARAMETERS = ('wheel_noise_fraction', 'extra_xy_diffusion', 'extra_heading_diffusion_deg')
FIELDS = ('speed_cm_s', 'repeat', 'duration_s', 'left_target', 'right_target',
          'left_cm_s', 'right_cm_s', 'x_cm', 'y_cm', 'heading_deg')

# All timing is local. A repeated start message cannot restart a finished trial.
ROBOT_PROGRAM = '''
motor_left_target = 0
motor_right_target = 0
timer_period[0] = 10
trial = 0
ticks = 0
limit = 1000
stage = 0
report = 0

@onevent
def noisestart(number, left, right, duration):
    global trial, ticks, limit, stage, motor_left_target, motor_right_target
    if number != trial and stage != 1:
        trial = number
        ticks = 0
        motor_left_target = 0
        motor_right_target = 0
        if button_center == 0 and 0 <= left <= 500 and 0 <= right <= 500 and 1 <= duration <= 30000:
            limit = duration
            stage = 1
            motor_left_target = left
            motor_right_target = right
        else:
            stage = 3

@onevent
def noisestop():
    global stage, motor_left_target, motor_right_target
    stage = 3
    motor_left_target = 0
    motor_right_target = 0

@onevent
def button_center():
    global stage, motor_left_target, motor_right_target
    if button_center == 1:
        stage = 3
        motor_left_target = 0
        motor_right_target = 0

@onevent
def timer0():
    global ticks, stage, report, motor_left_target, motor_right_target
    if stage == 1:
        ticks += 1
        if ticks >= limit:
            stage = 2
    if stage != 1:
        motor_left_target = 0
        motor_right_target = 0
    report += 1
    if report >= 10:
        report = 0
        emit('noisestatus', trial, ticks, stage, motor_left_target, motor_right_target, button_center)
'''


def parse_measurement(text):
    values = np.array([float(v) for v in text.replace(',', ' ').split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError('Enter three finite numbers: x_cm y_cm heading_deg')
    values[2] = wrap(values[2])
    return values


def endpoint(left, right, duration, wheelbase, noise):
    """Propagate the mission's actual midpoint motion and covariance equations."""
    # The test starts facing +Y; the mission EKF defines heading zero along +X.
    ekf = PoseEKF(wheelbase, state=[0., 0., 90.], covariance=np.zeros((3, 3)),
                  noise=dict(wheel_noise_floor=0., **noise))
    steps = max(1, int(np.ceil(duration/.05)))
    for _ in range(steps):
        ekf.predict(left, right, duration/steps)
    state = ekf.x.copy()
    state[2] = wrap(state[2]-90.)  # Report heading change from the starting direction.
    return state, ekf.P


def group_trials(rows, wheelbase):
    groups = []
    for speed in sorted({r['speed_cm_s'] for r in rows}):
        selected = [r for r in rows if r['speed_cm_s'] == speed]
        if len(selected) < 2:
            continue
        controls = np.array([[r['left_cm_s'], r['right_cm_s'], r['duration_s']] for r in selected])
        if not np.allclose(controls, controls[0]):
            raise ValueError('Trials of one speed must use identical commands and durations.')
        zero = dict.fromkeys(PARAMETERS, 0.)
        predicted, _ = endpoint(*controls[0], wheelbase, zero)
        observed = np.array([[r['x_cm'], r['y_cm'], r['heading_deg']] for r in selected])
        errors = observed-predicted
        errors[:, 2] = wrap(errors[:, 2])
        # Unwrap near the circular mean so -179/+179 do not produce huge scatter.
        circular_mean = np.degrees(np.angle(np.mean(np.exp(1j*np.deg2rad(errors[:, 2])))))
        errors[:, 2] = circular_mean+wrap(errors[:, 2]-circular_mean)
        bias = errors.mean(axis=0)
        centered = errors-bias
        bases = []
        for parameter in PARAMETERS:
            _, covariance = endpoint(*controls[0], wheelbase, dict(zero, **{parameter: 1.}))
            bases.append(covariance)
        groups.append(dict(speed=speed, n=len(selected), predicted=predicted, observed=observed,
                           bias=bias, scatter=centered.T@centered, bases=np.array(bases)))
    if len(groups) < 2:
        raise ValueError('Need at least two speeds with at least two measurements each to fit noise.')
    return groups


def fit_noise(groups, xy_measurement_std=.2, heading_measurement_std=1.):
    """Fit positive variance contributions, after removing a separate bias per speed.

    The likelihood uses n-1 degrees of freedom because each group's mean is fitted.
    Measurement uncertainty is kept separate from process uncertainty. Fixed-duration
    endpoint tests give approximate effective parameters, not a unique physical model.
    """
    from scipy.optimize import minimize
    scales = np.array([.02, .05, 1.])
    R = np.diag([xy_measurement_std**2]*2+[heading_measurement_std**2])
    bases = np.array([g['bases']*scales[:, None, None]**2 for g in groups])
    scatter = np.array([g['scatter'] for g in groups])
    degrees = np.array([g['n']-1 for g in groups])

    def objective(variances):
        covariance = R+np.einsum('p,gpij->gij', variances, bases)
        sign, logdet = np.linalg.slogdet(covariance)
        if np.any(sign <= 0):
            return 1e100, np.zeros(3)
        inverse = np.linalg.inv(covariance)
        score = .5*np.sum(degrees*logdet+np.einsum('gij,gji->g', inverse, scatter))
        derivative = degrees[:, None, None]*inverse-inverse@scatter@inverse
        gradient = .5*np.einsum('gij,gpji->p', derivative, bases)
        return score, gradient

    results = [minimize(objective, np.full(3, seed), jac=True, method='L-BFGS-B',
                        bounds=[(0., None)]*3, options=dict(maxiter=2000, ftol=1e-12))
               for seed in (.1, 1., 10.)]
    successful = [r for r in results if r.success and np.isfinite(r.fun)]
    if not successful:
        raise RuntimeError('Noise fit did not converge; raw measurements are preserved.')
    best = min(successful, key=lambda r: r.fun)
    parameters = dict(zip(PARAMETERS, np.sqrt(best.x)*scales))
    predicted_covariances = R+np.einsum('p,gpij->gij', best.x, bases)
    return parameters, predicted_covariances


def read_trials(csv_path, input_order, heading_positive='anticlockwise'):
    """Read measured trials, leaving their CSV unchanged."""
    rows, counts = [], {}
    with Path(csv_path).open(newline='', encoding='utf-8') as file:
        for line, row in enumerate(csv.DictReader(file), 2):
            speed = float(row['speed_cm_s'])
            counts[speed] = counts.get(speed, 0)+1
            if not row['repeat'].strip():
                print(f'CSV line {line}: missing repeat number; using {counts[speed]}.')
                row['repeat'] = counts[speed]
            values = {key: float(row[key]) for key in FIELDS}
            if not np.isfinite(list(values.values())).all() or values['duration_s'] <= 0:
                raise ValueError(f'Invalid measurement on CSV line {line}.')
            if input_order == 'forward-right':
                values['x_cm'], values['y_cm'] = values['y_cm'], values['x_cm']
            elif input_order == 'forward-left':
                values['x_cm'], values['y_cm'] = -values['y_cm'], values['x_cm']
            if heading_positive == 'clockwise':
                values['heading_deg'] = -values['heading_deg']
            values['heading_deg'] = wrap(values['heading_deg'])
            rows.append(values)
    return rows


def analyse(csv_path, input_order=None, heading_positive=None):
    csv_path = Path(csv_path)
    sidecar = csv_path.with_suffix('.json')
    metadata = (json.loads(sidecar.read_text(encoding='utf-8')) if sidecar.exists() else
                dict(robot=csv_path.stem.split('_')[0], wheelbase_cm=9.5,
                     measurement_xy_std_cm=.2, measurement_heading_std_deg=1.))
    if input_order is None:
        input_order = metadata.get('input_order', 'forward-left' if
                                  metadata.get('convention', '').startswith('x forward') else 'right-forward')
    heading_positive = heading_positive or metadata.get('heading_positive', 'anticlockwise')
    rows = read_trials(csv_path, input_order, heading_positive)
    groups = group_trials(rows, metadata['wheelbase_cm'])
    parameters, covariances = fit_noise(groups, metadata['measurement_xy_std_cm'],
                                      metadata['measurement_heading_std_deg'])
    result = dict(robot=metadata['robot'], estimates=parameters, wheel_noise_floor=0.,
                  input_order=input_order, input_heading_positive=heading_positive,
                  convention='x right cm; y forward cm; heading change anticlockwise deg',
                  measurement_xy_std_cm=metadata['measurement_xy_std_cm'],
                  measurement_heading_std_deg=metadata['measurement_heading_std_deg'],
                  measured_trials=len(rows),
                  note='Biases removed separately at each speed. Validate on other durations and turns; config unchanged.',
                  groups=[dict(speed_cm_s=g['speed'], trials=g['n'], bias=g['bias'].tolist(),
                               observed_covariance=(g['scatter']/(g['n']-1)).tolist(),
                               fitted_covariance=P.tolist()) for g, P in zip(groups, covariances)])
    result_path = csv_path.with_name(csv_path.stem+'_fit.json')
    result_path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    figure_path = plot_results(groups, covariances, csv_path)
    print('\nEstimated EKF parameters (mission config was NOT changed):')
    print(json.dumps(parameters, indent=2))
    print(f'{len(rows)} measured trials at {len(groups)} speeds; CSV input order: {input_order}; heading positive: {heading_positive}.')
    print('Wheel noise floor held at zero. Diffusion units: cm/sqrt(s), deg/sqrt(s).')
    print('wheel_noise_fraction is the coefficient in sigma = c*abs(v)*sqrt(dt).')
    print('Five repeats per speed give rough estimates; zero fits mean no resolved contribution.')
    print('Residual mean errors are calibration biases, not included in the random-noise fit.')
    print('Assumed measurement standard deviations:', metadata['measurement_xy_std_cm'],
          'cm and', metadata['measurement_heading_std_deg'], 'deg.')
    for g in groups:
        print(f"  {g['speed']:g} cm/s: mean x/y/heading error = "
              f"{g['bias'][0]:+.2f} cm, {g['bias'][1]:+.2f} cm, {g['bias'][2]:+.2f} deg")
    print('Fit:', result_path, '\nPlot:', figure_path)
    return result


def plot_results(groups, covariances, csv_path=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    columns = min(3, len(groups)+1)
    rows = int(np.ceil((len(groups)+1)/columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.5*columns, 4*rows),
                                layout='constrained', squeeze=False)
    for ax, g, P in zip(axes.ravel()[:-1], groups, covariances):
        residuals = g['observed'][:, :2]-g['predicted'][:2]
        ax.scatter(*residuals.T, label='Measured - predicted')
        ax.plot(0, 0, 'kx', label='Model prediction')
        ax.plot(*g['bias'][:2], 'r+', markersize=10, label='Mean error')
        values, vectors = np.linalg.eigh(P[:2, :2])
        angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))
        diameters = 2*np.sqrt(5.991*np.maximum(values, 0))
        ax.add_patch(Ellipse(g['bias'][:2], diameters[-1], diameters[0], angle=angle,
                             fill=False, edgecolor='orange', label='Fitted 95% scatter ellipse'))
        ax.set_title(f"{g['speed']:g} cm/s ({g['n']} trials)")
        ax.set_xlabel('Rightward error [cm]'); ax.set_ylabel('Forward error [cm]')
        ax.set_aspect('equal', adjustable='datalim'); ax.grid(alpha=.3)
        ax.autoscale_view()
    for ax in axes.ravel()[len(groups):-1]:
        ax.set_axis_off()
    ax = axes.ravel()[-1]
    speed = [g['speed'] for g in groups]
    ax.errorbar(speed, [g['bias'][2] for g in groups],
                yerr=[np.sqrt(g['scatter'][2, 2]/(g['n']-1)) for g in groups],
                fmt='o', capsize=4, label='Measured mean +/- std')
    ax.plot(speed, [np.sqrt(P[2, 2]) for P in covariances], '--', label='Fitted std')
    ax.set(xlabel='Requested speed [cm/s]', ylabel='Heading error [deg]', title='Heading bias and repeatability')
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    axes[0, 0].legend(fontsize=7)
    figure.suptitle('Odometry endpoint repeatability: systematic bias separated from scatter')
    if csv_path is None:
        return figure
    path = Path(csv_path).with_suffix('.png')
    figure.savefig(path, dpi=160); plt.close(figure)
    return path


async def collect(args, robot_id, model, csv_path):
    from tdmclient import ClientAsync, NodeLockError
    from tdmclient.repl import TDMConsole
    from tdmclient.util import transpiler_events_to_register

    def checked(result, action):
        if result is not None:
            raise RuntimeError(f'{action}: {result}')

    with ClientAsync() as client:
        node = await client.wait_for_node(timeout=8, node_id=robot_id)
        if node is None:
            raise RuntimeError(f'{args.robot} not found. Start TDM and check the dongle.')
        locked, listening, latest = False, False, None

        def receive(source, name, values):
            nonlocal latest
            if name == 'noisestatus' and len(values) == 6:
                latest = tuple(map(int, values))

        try:
            # lock() returns the node on success and raises NodeLockError on failure.
            try:
                await node.lock()
            except NodeLockError as exc:
                raise RuntimeError('Robot is busy. Exit main.py with q or Ctrl+C before running this script.') from exc
            locked = True
            program = TDMConsole.transpile(ROBOT_PROGRAM)
            checked(await node.register_events(transpiler_events_to_register(program)), 'Register events')
            checked(await node.compile(program.get_output()), 'Compile')
            node.add_event_received_listener(receive); listening = True
            checked(await node.watch(events=True), 'Watch events')
            checked(await node.run(), 'Run')
            began = time.monotonic()
            while latest is None:
                if time.monotonic()-began > 5:
                    raise RuntimeError('No startup status received from the robot.')
                await client.sleep(.02)
            print(f'Connected to {args.robot}. Timing is local; CENTRE cancels.', flush=True)
            print('Measure from the same axle-centre origin; initial heading = 0 deg.')
            print('x = RIGHT cm; y = forward cm; heading change = anticlockwise deg (right turns negative).')
            await input_while_connected(client, 'Place robot at the start. ENTER starts trial 1: ')
            trial = 0
            with csv_path.open('w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS); writer.writeheader(); file.flush()
                for speed in args.speeds:
                    left, right = model.target('left', speed), model.target('right', speed)
                    for repeat in range(1, args.repeats+1):
                        trial += 1
                        print(f'\nTrial {trial}/{len(args.speeds)*args.repeats}: {speed:g} cm/s, '
                              f'repeat {repeat}/{args.repeats}, targets ({left}, {right})', flush=True)
                        if latest[-1]:
                            raise RuntimeError('Release the centre button before starting a trial.')
                        requested, acknowledged, last_print = time.monotonic(), False, -1
                        node.send_send_events({'noisestart': [trial, left, right, int(round(args.seconds*100))]})
                        while True:
                            await client.sleep(.02)
                            number, ticks, stage, actual_l, actual_r, centre = latest
                            if number != trial:
                                if time.monotonic()-requested > 5:
                                    raise RuntimeError('Trial start not acknowledged. Robot timer still stops locally.')
                                continue
                            acknowledged = True
                            if stage == 3:
                                raise RuntimeError('Trial cancelled with centre button; partial trial not included.')
                            elapsed = ticks/100
                            if int(elapsed) != last_print:
                                last_print = int(elapsed)
                                print(f'  {elapsed:4.1f}/{args.seconds:g} s | targets {actual_l}, {actual_r}', flush=True)
                            if stage == 2 and actual_l == actual_r == 0:
                                break
                            if acknowledged and time.monotonic()-requested > args.seconds+8:
                                raise RuntimeError('Completion status missing; local trial timer stops the motors.')
                        print('Stopped. Measure endpoint and heading, then replace robot at start.', flush=True)
                        final = trial == len(args.speeds)*args.repeats
                        while True:
                            prompt = 'Enter x_cm y_cm heading_deg; ENTER '+('saves final trial: ' if final else 'STARTS NEXT TRIAL: ')
                            try:
                                measured = parse_measurement(await input_while_connected(client, prompt))
                                break
                            except ValueError as exc:
                                print(exc, flush=True)
                        writer.writerow(dict(speed_cm_s=speed, repeat=repeat, duration_s=elapsed,
                                             left_target=left, right_target=right,
                                             left_cm_s=model.speed('left', left), right_cm_s=model.speed('right', right),
                                             x_cm=measured[0], y_cm=measured[1], heading_deg=measured[2]))
                        file.flush()
        finally:
            if locked:
                try:
                    node.send_send_events({'noisestop': []})
                    await client.sleep(.3)
                finally:
                    if listening:
                        node.remove_event_received_listener(receive)
                    node.send_unlock_node(ignore_disconnected_error=True)
                    await client.sleep(.1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', default='TP451')
    parser.add_argument('--config', type=Path, default=PROJECT_DIR/'project/config.json')
    parser.add_argument('--speeds', nargs='+', type=float, default=[7., 9., 11.], metavar='CM_S')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--measurement-xy-std', type=float, default=.2, help='Assumed endpoint measurement std [cm]')
    parser.add_argument('--measurement-heading-std', type=float, default=1., help='Assumed heading measurement std [deg]')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_DIR/'project/calibrations/noise')
    parser.add_argument('--analyse', type=Path, metavar='CSV', help='Fit and plot saved data without connecting a robot')
    parser.add_argument('--input-order', choices=['right-forward', 'forward-right', 'forward-left'],
                        help='Coordinate order in --analyse input; defaults to the recording metadata')
    parser.add_argument('--heading-positive', choices=['anticlockwise', 'clockwise'],
                        help='Heading sign in --analyse input; defaults to the recording metadata')
    args = parser.parse_args(argv)
    if args.analyse:
        analyse(args.analyse, args.input_order, args.heading_positive)
        return
    if (not np.isfinite(args.speeds).all() or min(args.speeds) <= 0 or len(set(args.speeds)) != len(args.speeds) or len(args.speeds) < 2
            or args.repeats < 2 or not np.isfinite(args.seconds) or not .1 <= args.seconds <= 300
            or not np.isfinite([args.measurement_xy_std, args.measurement_heading_std]).all()
            or min(args.measurement_xy_std, args.measurement_heading_std) <= 0):
        parser.error('Use at least two distinct positive speeds, repeats >= 2, duration .1..300 s and positive measurement stds.')
    # Check analysis dependencies before collecting any measurements.
    import scipy.optimize
    import matplotlib
    config = json.loads(args.config.read_text(encoding='utf-8'))
    registry = json.loads((PROJECT_DIR/config['robot_registry']).read_text(encoding='utf-8'))
    if args.robot not in registry:
        parser.error(f'Unknown robot: {args.robot}')
    item = registry[args.robot]
    calibration = PROJECT_DIR/item.get('calibration', str(Path(config['motor_calibration_dir'])/f'{args.robot}_motor_calibration.npz'))
    model = WheelModel.load(calibration)
    if max(args.speeds) > min(model.lookup['left'][-1], model.lookup['right'][-1]):
        parser.error('A requested speed exceeds the calibrated wheel response.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir/f'{args.robot}_noise_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
    metadata = dict(robot=args.robot, uuid=item['id'], calibration=str(calibration),
                    wheelbase_cm=model.wheelbase_cm, speeds_cm_s=args.speeds, repeats=args.repeats,
                    seconds=args.seconds, measurement_xy_std_cm=args.measurement_xy_std,
                    measurement_heading_std_deg=args.measurement_heading_std,
                    wheel_coefficients_cm_s={k:v.tolist() for k,v in model.coefficients.items()},
                    target_range=model.target_range.tolist(),
                    convention='x right cm; y forward cm; heading change anticlockwise deg; initial pose [0,0,0]')
    csv_path.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print('Raw data:', csv_path, flush=True)
    print(f'{len(args.speeds)*args.repeats} trials; {len(args.speeds)*args.repeats*args.seconds:g} s motor time.')
    from tdmclient import ClientAsync
    try:
        ClientAsync.run_async_program(lambda: collect(args, item['id'], model, csv_path))
    except (KeyboardInterrupt, Exception) as exc:
        print(f'\nExperiment stopped: {exc or type(exc).__name__}.')
        if csv_path.is_file():
            print(f'Completed measurements remain in {csv_path}')
        else:
            print('No measurements were collected.')
        return
    analyse(csv_path)


if __name__ == '__main__':
    main()
