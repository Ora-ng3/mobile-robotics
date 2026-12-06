"""Plot the measured rear-sensor calibration stored in navigation/config.json.

From Repo: python utils/plot_rear_calibration.py
The PNG is saved in images; --show also opens the figure.
"""
import argparse
import json
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]


def plot_rear_calibration(settings):
    """Return a figure; the caller decides whether to display or save it."""
    import matplotlib.pyplot as plt

    samples = np.asarray(settings['rear_calibration_cm'], dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError('Expected rows of distance_cm, left_raw, right_raw.')
    samples = samples[np.argsort(samples[:, 0])]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for column, name in [(1, 'Rear left (sensor 5)'), (2, 'Rear right (sensor 6)')]:
        ax.plot(samples[:, 0], samples[:, column], 'o-', label=name)
    ax.axvline(settings['stop_distance_cm'], color='black', linestyle='--', linewidth=1,
               label=f"Docking target: {settings['stop_distance_cm']:g} cm")
    ax.set(xlabel='Distance to wall [cm]', ylabel='Raw proximity reading',
           title='Rear proximity calibration: measurements and linear interpolation')
    ax.grid(alpha=.25)
    ax.legend()
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT_DIR/'navigation/config.json')
    parser.add_argument('--output', type=Path, default=PROJECT_DIR/'images/rear_proximity_calibration.png')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)
    if not args.show:
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    config = json.loads(args.config.read_text(encoding='utf-8'))
    figure = plot_rear_calibration(config['docking'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    print('Saved:', args.output)
    if args.show:
        plt.show()
    plt.close(figure)


if __name__ == '__main__':
    main()
