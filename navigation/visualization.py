"""Optional notebook plots, colour picking and live overlays.

Plot functions return figures; use plt.show() in a notebook when desired.
Only choose_cardboard_colour opens an interactive OpenCV window.
"""
import cv2
import numpy as np


def show_image(image, title='', ax=None):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7))
    if image.ndim == 3:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(image, cmap='gray', vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis('off')
    return ax


def plot_segmentation(image, result):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, (title, data) in zip(axes.ravel(), [
        ('Input', image), ('Saturation', result['saturation']),
        (f"Saturation > {result['threshold']:.3f}", result['threshold_mask']),
        ('Marker replacement', result['marker_mask']), ('Clean land', result['land_mask'])
    ]):
        show_image(data, title, ax)
    axes.ravel()[-1].axis('off')
    fig.tight_layout()
    return fig


def plot_boxes(image, boxes):
    ax = show_image(image, 'Fitted square boxes')
    for box in boxes:
        closed = np.vstack([box['corners_px'], box['corners_px'][0]])
        ax.plot(*closed.T, color='cyan')
        ax.text(*box['center_px'], str(box['island']), color='lime')
    return ax.figure


def plot_graph(image, network, plan=None):
    ax = show_image(image, 'Sea visibility graph and boarding ports')
    overlay = np.zeros((*network.terrain.sea_free.shape, 4))
    overlay[network.terrain.sea_free] = [0., 1., 0., .3]
    ax.imshow(overlay)
    for a, neighbours in network.adjacency.items():
        for b in neighbours:
            if a < b and network.nodes[a]['domain'] == network.nodes[b]['domain']:
                points = np.array([network.nodes[i]['xy_px'] for i in (a, b)])
                ax.plot(*points.T, color='cyan' if network.nodes[a]['domain']=='sea' else 'lime', alpha=.5)
    for port in network.boarding:
        line = np.array([port['land_xy_px'], port['sea_xy_px']])
        ax.plot(*line.T, '--', color='orange')
    for point in network.points['rejected']:
        ax.plot(*point['xy_px'], 'rx')
    if plan:
        for name, path in plan['paths_px'].items():
            ax.plot(*path.T, 'o-', label=name)
        ax.legend()
    return ax.figure


def plot_height_correction(image, detected, geometry):
    """Compare raw and height-corrected XY on the terrain view."""
    ax = show_image(image, 'Height correction: red before, green after')
    for role, marker in geometry.markers.items():
        marker_id = marker['id']
        if marker_id not in detected:
            continue
        before = geometry.marker_points(detected[marker_id], marker_id, False).mean(axis=0)
        after = geometry.marker_points(detected[marker_id], marker_id, True).mean(axis=0)
        ax.plot(*before, 'rx')
        ax.plot(*after, 'go')
        ax.plot([before[0], after[0]], [before[1], after[1]], 'y-')
        ax.text(*after, role)
    return ax.figure


def plot_estimates(time_s, raw_poses, estimates, covariances=None):
    """Arrays are N×3 in cm/cm/deg; covariance is N×3×3 in matching units."""
    import matplotlib.pyplot as plt
    raw, estimates = np.asarray(raw_poses), np.asarray(estimates)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, label in enumerate(('X [cm]', 'Y [cm]', 'Heading [deg]')):
        axes[i].plot(time_s, raw[:, i], '.', alpha=.4, label='Camera')
        axes[i].plot(time_s, estimates[:, i], label='EKF')
        if covariances is not None:
            sigma = np.sqrt(np.asarray(covariances)[:, i, i])
            axes[i].fill_between(time_s, estimates[:, i]-2*sigma, estimates[:, i]+2*sigma, alpha=.2)
        axes[i].set(xlabel='Time [s]', ylabel=label)
        axes[i].legend()
    fig.tight_layout()
    return fig


def choose_cardboard_colour(image, radius_px=10):
    if __package__:
        from .map import sample_colour
    else:
        from map import sample_colour
    selected = []
    window = 'Click cardboard; Enter accepts; Esc cancels'
    preview = image.copy()
    def clicked(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected[:] = [sample_colour(image, (x, y), radius_px)]
            preview[:] = image
            cv2.circle(preview, (x, y), radius_px, (0, 255, 0), 2)
            print('Selected cardboard BGR:', np.round(selected[0], 1))
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.setMouseCallback(window, clicked)
    cv2.imshow(window, preview)
    try:
        while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.imshow(window, preview)
            key = cv2.waitKey(20)&255
            if key == 27:
                return None
            if key in (10, 13) and selected:
                return selected[0]
    finally:
        cv2.destroyWindow(window)
    return None


def draw_live(image, mission, localization, raw_poses):
    """Return a BGR image. The caller decides whether/where to display it."""
    geometry = mission.geometry
    view = image.copy()
    for name, path in mission.plan['paths_px'].items():
        colour = (70, 230, 70) if name in ('explorer_pickup', 'final_walk') else (240, 190, 50)
        cv2.polylines(view, [np.rint(path).astype(np.int32)], False, colour, 2)
    for path in mission.motion.replanned_paths.values():
        cv2.polylines(view, [np.rint(path).astype(np.int32)], False, (255, 80, 255), 2)
    for role, tracker in localization.filters.items():
        if not tracker.initialized:
            continue
        point = np.rint(geometry.world_to_pixel(tracker.ekf.x[:2])).astype(int)
        sigma = np.sqrt(np.linalg.eigvalsh(tracker.ekf.P[:2, :2]).max())
        radius = min(3000, int(np.sqrt(5.991)*sigma*geometry.pixels_per_cm))
        cv2.circle(view, tuple(point), radius, (60, 230, 80), 1)
        cv2.circle(view, tuple(point), 5, (60, 230, 80), -1)
        angle = np.deg2rad(tracker.ekf.x[2])
        tip = point+np.rint(25*np.array([np.cos(angle), -np.sin(angle)])).astype(int)
        cv2.arrowedLine(view, tuple(point), tuple(tip), (60, 230, 80), 2)
        if role in raw_poses:
            raw = tuple(np.rint(geometry.world_to_pixel(raw_poses[role][:2])).astype(int))
            cv2.circle(view, raw, 4, (30, 30, 240), -1)
        cv2.putText(view, role, tuple(point+[8, -8]), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    lines = [mission.phase, 'Ferry camera: '+localization.source]
    if localization.detector.pending:
        lines.append('RELOCALIZING: both robots paused')
    if mission.motion.replan_pending:
        lines.append('A* waiting: '+', '.join(mission.motion.replan_pending))
    for i, line in enumerate(lines):
        cv2.putText(view, line, (10, 25+25*i), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
    return view
