"""Plot saved per-wheel fits, measured deviations and excluded calibration trials.

From Repo: python utils/plot_odometry_calibration.py
Defaults to the robots selected in project/config.json.
Example: python utils/plot_odometry_calibration.py --robots 699 TP451 --show
"""
import argparse
import json
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]


def plot_odometry_calibration(calibrations):
    """Return a figure from {robot_name: NPZ_path}, without refitting or changing data."""
    import matplotlib.pyplot as plt

    if not calibrations:
        raise ValueError('Select at least one robot calibration.')
    figure, axes = plt.subplots(len(calibrations), 2, figsize=(11, 3.8*len(calibrations)),
                                squeeze=False, layout='constrained')
    for (name, path), (speed_ax, deviation_ax) in zip(calibrations.items(), axes):
        with np.load(path, allow_pickle=False) as data:
            targets = data['targets']
            keep = data['used_for_fit'].astype(bool)
            curve_targets = np.linspace(*data['target_range'], 250)
            for wheel, colour in [('left', 'tab:blue'), ('right', 'tab:orange')]:
                speeds = data[wheel+'_speed_mm_s']/10  # Report uses cm/s.
                curve = np.polyval(data[wheel+'_coeffs'], curve_targets)/10
                speed_ax.plot(curve_targets, curve, color=colour, label=f'{wheel.title()} wheel fit')
                speed_ax.scatter(targets[keep], speeds[keep], color=colour, s=30)
                speed_ax.scatter(targets[~keep], speeds[~keep], color='crimson', marker='x', s=60)
            # Opposite-sign deviations identify the trials excluded from both fits.
            deviation = data['deviation_mm']/10
            deviation_ax.axhline(0, color='gray', linewidth=1)
            deviation_ax.scatter(targets[keep], deviation[keep], label='Retained trials', s=45)
            if np.any(~keep):
                deviation_ax.scatter(targets[~keep], deviation[~keep], color='crimson',
                                     marker='x', s=65, label='Excluded: opposite deviation')
            deviation_ax.set(title=f'Robot {name}: measured lateral deviation',
                             ylabel='Deviation [cm], positive right')
            speed_ax.set(title=f'Robot {name}: quadratic wheel calibration', ylabel='Wheel speed [cm/s]')
            for ax in (speed_ax, deviation_ax):
                ax.set_xlabel('Motor target')
                ax.set_xticks(np.sort(np.unique(targets)))
                ax.grid(alpha=.25)
                ax.legend(fontsize=9)
    return figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT_DIR/'project/config.json')
    parser.add_argument('--robots', nargs='+', help='Robot names; defaults to the configured mission robots')
    parser.add_argument('--output', type=Path, default=PROJECT_DIR/'images/odometry_calibration.png')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    registry = json.loads((PROJECT_DIR/config['robot_registry']).read_text(encoding='utf-8'))
    names = args.robots or [robot['name'] for robot in config['robots'].values()]
    calibrations = {}
    for name in names:
        default = str(Path(config['motor_calibration_dir'])/f'{name}_motor_calibration.npz')
        calibrations[name] = PROJECT_DIR/registry.get(name, {}).get('calibration', default)
    if not args.show:
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure = plot_odometry_calibration(calibrations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    print('Saved:', args.output)
    if args.show:
        plt.show()
    plt.close(figure)


if __name__ == '__main__':
    main()
