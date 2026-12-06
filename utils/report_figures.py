"""Notebook figures from measured CSV data. Functions return figures, never show them.

Vision-stage figures reuse project.visualization and utils.media_generation.
These helpers display camera accuracy and the existing mission log without hardware.
"""
import csv
from pathlib import Path

import numpy as np


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def plot_camera_errors(reference, camera):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    reference, camera = np.asarray(reference, float), np.asarray(camera, float)
    error = camera-reference
    bias = error.mean(axis=0)
    covariance = np.cov(error, rowvar=False, ddof=1)
    std = np.sqrt(np.diag(covariance))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    axes[0].scatter(*reference.T, marker='+', s=70, label='Floor reference positions')
    axes[0].scatter(*camera.T, s=22, label='Camera positions')
    for a, b in zip(reference, camera):
        axes[0].plot([a[0], b[0]], [a[1], b[1]], color='gray', linewidth=.7)
    axes[0].set(title=f'{len(reference)} recorded pairs', xlabel='X [cm]', ylabel='Y [cm]')
    axes[1].scatter(*error.T, label='Camera - reference')
    axes[1].plot(*bias, 'r+', markersize=12, label='Mean error')
    values, vectors = np.linalg.eigh(covariance)
    angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))
    axes[1].add_patch(Ellipse(bias, 2*np.sqrt(5.991*max(values[-1], 0)),
                             2*np.sqrt(5.991*max(values[0], 0)), angle=angle,
                             fill=False, color='orange', label='95% scatter ellipse'))
    axes[1].set(title=f'Std X/Y: {std[0]:.2f} / {std[1]:.2f} cm',
                xlabel='X error [cm]', ylabel='Y error [cm]')
    for ax in axes:
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    return figure


def mission_arrays(rows, robot):
    """Mask stale direct camera positions: the logger retains the last seen pose."""
    selected = [r for r in rows if r['robot'] == robot]
    if not selected:
        raise ValueError(f'No logged measurements for {robot}.')
    time = np.array([float(r['time_s']) for r in selected])
    camera = np.array([[float(r['camera_'+key]) for key in ('x_cm', 'y_cm', 'heading_deg')] for r in selected])
    estimated = np.array([[float(r[key]) for key in ('x_cm', 'y_cm', 'heading_deg')] for r in selected])
    std = np.array([[float(r['std_'+key]) for key in ('x_cm', 'y_cm', 'heading_deg')] for r in selected])
    age = np.array([float(r['camera_age_s']) for r in selected])
    camera[age > .5] = np.nan
    return time, camera, estimated, std, age


def plot_mission_trajectory(rows):
    import matplotlib.pyplot as plt
    robots = list(dict.fromkeys(r['robot'] for r in rows))
    figure, axes = plt.subplots(1, len(robots), figsize=(6*len(robots), 5),
                                squeeze=False, layout='constrained')
    for ax, robot in zip(axes.ravel(), robots):
        _, camera, estimated, _, _ = mission_arrays(rows, robot)
        # Do not draw a navigation segment across a detected relocation.
        path = estimated[:, :2].copy()
        jumps = np.r_[False, np.linalg.norm(np.diff(path, axis=0), axis=1) > 15.]
        path[jumps] = np.nan
        ax.plot(*path.T, linewidth=1.5, label='EKF estimate')
        ax.scatter(*camera[:, :2].T, s=9, alpha=.5, label='Fresh direct camera observations')
        ax.plot(*estimated[0, :2], 'go', label='Start')
        ax.plot(*estimated[-1, :2], 'rx', label='Last estimate')
        ax.set(title=robot.title(), xlabel='X [cm]', ylabel='Y [cm]')
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    return figure


def shade_marker_gaps(figure, time, age):
    """Shade absence of the robot's own marker, not necessarily all camera updates."""
    missing = age > .5
    starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
    ends = np.flatnonzero(missing & ~np.r_[missing[1:], False])
    for ax in figure.axes:
        for start, end in zip(starts, ends):
            ax.axvspan(time[start], time[end], color='gray', alpha=.12)
    return figure
