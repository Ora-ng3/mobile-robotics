"""Generate report figures and a compact GIF from saved mission recordings.

From Repo: python utils/media_generation.py
Defaults: project/outputs/mission_camera.png and mission_video.mp4 -> images/.
An image's JSON sidecar supplies its original settings unless --config is given.
GIF conversion needs FFmpeg on PATH or: python -m pip install imageio-ffmpeg
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from project.camera import CameraCalibration, MapGeometry, detect_markers
from project.map import segment_land, build_terrain
from project.path_planning import create_points, build_graph, plan_mission
from project.runtime import load_config
from project.visualization import show_image, plot_segmentation, plot_boxes, plot_graph


def plot_hsv_channels(image):
    """Display actual H/S/V values without changing the segmentation algorithm."""
    import matplotlib.pyplot as plt
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    figure, axes = plt.subplots(1, 4, figsize=(13, 5), layout='constrained')
    show_image(image, 'Top view', axes[0])
    for ax, channel, title, maximum in zip(axes[1:], cv2.split(hsv),
            ['Hue (0-179)', 'Saturation (0-255)', 'Value (0-255)'], [179, 255, 255]):
        plot = ax.imshow(channel, cmap='gray', vmin=0, vmax=maximum)
        ax.set_title(title)
        ax.axis('off')
        figure.colorbar(plot, ax=ax, fraction=.046, pad=.03)
    return figure


def plot_morphology(result, settings):
    """Show the opening intermediate omitted from segment_land's return values."""
    import matplotlib.pyplot as plt
    radius = settings['morphology_radius_px']
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    opened = cv2.morphologyEx(result['marker_mask'], cv2.MORPH_OPEN, kernel)
    figure, axes = plt.subplots(1, 3, figsize=(11, 5), layout='constrained')
    for ax, image, title in zip(axes, [result['marker_mask'], opened, result['land_mask']],
            ['Marker-filled threshold', 'After opening', 'After opening + closing']):
        show_image(image, title, ax)
    return figure


def plot_polygons(image, land_mask, settings):
    """Illustrate the same contour simplification used inside fit_boxes."""
    import matplotlib.pyplot as plt
    contours, _ = cv2.findContours(land_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    figure, axes = plt.subplots(1, 2, figsize=(9, 6), layout='constrained')
    show_image(image, 'Segmentation contours', axes[0])
    show_image(image, 'Contours and simplified polygons', axes[1])
    for contour in contours:
        epsilon = settings['polygon_epsilon_ratio']*cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        original = contour.reshape(-1, 2)
        original = np.vstack([original, original[0]])
        simplified = np.vstack([polygon, polygon[0]])
        axes[0].plot(*original.T, color='cyan', linewidth=1)
        axes[1].plot(*original.T, color='cyan', linewidth=.8)
        axes[1].plot(*simplified.T, 'o-', color='orange', markersize=3)
    return figure


def plot_accessible_sea(image, terrain):
    ax = show_image(image, f'Accessible ferry-centre space (clearance {terrain.clearance_cm:g} cm)')
    overlay = np.zeros((*terrain.sea_free.shape, 4))
    overlay[terrain.sea_free] = [0, 1, 0, .3]
    ax.imshow(overlay)
    return ax.figure


def plot_ports(image, terrain, settings):
    """Show accepted approaches and rejected points without requiring robot poses."""
    points = create_points(terrain, settings)
    figure = plot_accessible_sea(image, terrain)
    ax = figure.axes[0]
    for port in points['boarding']:
        line = np.array([port['land_xy_px'], port['sea_xy_px']])
        ax.plot(*line.T, '--', color='orange')
        ax.plot(*port['midpoint_px'], 's', color='white', markersize=3)
        ax.plot(*port['sea_xy_px'], 'o', color='orange', markersize=4)
    centres = np.array([box['center_px'] for box in terrain.boxes])
    ax.scatter(*centres.T, color='lime', s=18, label='Land centres')
    for point in points['rejected']:
        ax.plot(*point['xy_px'], 'rx', markersize=5)
    ax.set_title('Boarding lines: land centre, coast midpoint and sea approach')
    return figure


def generate_figures(image_path, config, output_dir):
    """Reuse the runner's geometry, segmentation, square fitting and planning."""
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    def save(name, figure):
        path = output_dir/name
        try:
            figure.savefig(path, dpi=150, bbox_inches='tight')
            saved.append(path)
        finally:
            plt.close(figure)

    raw = cv2.imread(str(image_path))
    if raw is None:
        raise FileNotFoundError(f'Cannot read raw camera image: {image_path}')
    profile = config['camera']['profiles'][config['camera']['active']]
    calibration = CameraCalibration(PROJECT_DIR/profile['calibration'])
    image = calibration.undistort(raw)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    show_image(raw, 'Raw camera image', axes[0])
    show_image(image, 'Lens distortion corrected', axes[1])
    save('camera_correction.png', figure)
    detected = detect_markers(image, config['aruco_dictionary'])
    geometry = MapGeometry.from_markers(detected, calibration.new_matrix,
                                        (image.shape[1], image.shape[0]), config)
    top = geometry.observe(image, config['aruco_dictionary'])
    save('top_down.png', show_image(top['image'], 'Rectified and cropped map').figure)
    save('hsv_channels.png', plot_hsv_channels(top['image']))

    settings = deepcopy(config['segmentation'])
    colour_file = PROJECT_DIR/settings['sample_file'].format(camera=config['camera']['active'])
    if '_capture' not in config and colour_file.is_file():
        settings['cardboard_bgr'] = json.loads(colour_file.read_text(encoding='utf-8'))['bgr']
    result = segment_land(top['image'], detected, geometry, settings)
    save('segmentation_steps.png', plot_segmentation(top['image'], result))
    save('morphology.png', plot_morphology(result, settings))
    save('polygon_simplification.png', plot_polygons(top['image'], result['land_mask'], config['map']))
    terrain = build_terrain(result, geometry.pixels_per_cm, config['map'], config['planning'])
    figure = plot_boxes(top['image'], terrain.boxes)
    figure.axes[0].scatter(*np.array([b['center_px'] for b in terrain.boxes]).T, color='lime', s=20)
    save('square_fitting.png', figure)
    figure, axes = plt.subplots(1, 2, figsize=(9, 6), layout='constrained')
    show_image(result['land_mask'], 'Clean segmentation', axes[0])
    show_image(terrain.mask, 'Union of fitted squares', axes[1])
    save('fitted_land_mask.png', figure)
    save('accessible_sea.png', plot_accessible_sea(top['image'], terrain))
    save('candidate_ports.png', plot_ports(top['image'], terrain, config['planning']))
    # Vision figures remain useful even if this particular scene cannot be planned.
    try:
        starts = {r: geometry.world_to_pixel(p[:2]) for r,p in top['poses'].items()}
        network = build_graph(terrain, starts, config['planning'])
        save('visibility_graph.png', plot_graph(top['image'], network))
        pizza = config['markers']['pizzeria']['id']
        goal = geometry.marker_points(detected[pizza], pizza).mean(axis=0)
        plan = plan_mission(network, goal)
        figure = plot_graph(top['image'], network, plan)
        figure.axes[0].set_title(f"Complete mission route ({plan['cost_cm']:.1f} cm)")
        save('complete_route.png', figure)
    except (ValueError, KeyError) as exc:
        print(f'Planning illustrations skipped: {exc}')
    print(f'Generated {len(saved)} figures from {image_path} (camera: {config["camera"]["active"]}).')
    return saved


def video_to_gif(video_path, output_path, skip_seconds=3., fps=10., width=300, colours=96,
                 duration=None, speed=2., dither='bayer'):
    """Two FFmpeg passes build one palette and stream a reduced GIF without loading all frames."""
    if skip_seconds < 0 or fps <= 0 or speed <= 0 or width < 1 or not 4 <= colours <= 256 or (duration is not None and duration <= 0):
        raise ValueError('Invalid GIF settings: require skip >= 0, FPS/speed/width/duration > 0 and 4..256 colours.')
    if dither not in ('sierra2_4a', 'bayer', 'none'):
        raise ValueError('Unsupported GIF dithering method.')
    executable = shutil.which('ffmpeg')
    if executable is None:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError('GIF conversion needs FFmpeg or: python -m pip install imageio-ffmpeg') from exc
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    video = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = video.read()
        if not ok:
            raise ValueError(f'Cannot read video: {video_path}')
        input_fps, count = video.get(cv2.CAP_PROP_FPS), video.get(cv2.CAP_PROP_FRAME_COUNT)
        if input_fps > 0 and count > 0 and skip_seconds >= count/input_fps:
            raise ValueError(f'Video is too short to remove its first {skip_seconds:g} seconds.')
    finally:
        video.release()
    target_width = min(width, frame.shape[1])
    target_height = max(1, round(frame.shape[0]*target_width/frame.shape[1]))
    # Accelerate before sampling frames, so 2x playback also reduces file size.
    filters = f'setpts=(PTS-STARTPTS)/{speed},fps={fps},scale={target_width}:{target_height}:flags=lanczos'
    prefix = [executable, '-hide_banner', '-loglevel', 'error', '-y', '-ss', str(skip_seconds)]
    if duration is not None:
        prefix += ['-t', str(duration)]
    prefix += ['-i', str(video_path)]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def convert(arguments):
        result = subprocess.run(arguments, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError('FFmpeg failed: '+result.stderr[-1500:])

    with tempfile.TemporaryDirectory(prefix='thymio_gif_') as directory:
        palette = str(Path(directory)/'palette.png')
        convert(prefix + ['-vf', filters+f',palettegen=max_colors={colours}:stats_mode=full',
                                  '-frames:v', '1', '-update', '1', palette])
        convert(prefix + ['-i', palette, '-lavfi',
            f'[0:v]{filters}[v];[v][1:v]paletteuse=dither={dither}:bayer_scale=3:diff_mode=rectangle',
            '-loop', '0', str(output_path)])
    print(f'GIF: {output_path} ({output_path.stat().st_size/1e6:.2f} MB; {speed:g}x speed; skipped {skip_seconds:g} s)')
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Override the snapshot settings')
    parser.add_argument('--camera', help='Override the camera calibration profile')
    parser.add_argument('--image', type=Path, help='Raw image; defaults to project/outputs/mission_camera.png')
    parser.add_argument('--video', type=Path, help='MP4; defaults to mission_video.mp4 beside the image')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_DIR/'images')
    parser.add_argument('--skip-video', action='store_true')
    parser.add_argument('--video-only', action='store_true')
    parser.add_argument('--skip-seconds', type=float, default=3.)
    parser.add_argument('--gif-fps', type=float, default=10., help='Output frames per second (default: 10)')
    parser.add_argument('--gif-width', type=int, default=300)
    parser.add_argument('--gif-colours', type=int, default=96)
    parser.add_argument('--gif-speed', type=float, default=2., help='Playback speed multiplier (default: 2)')
    parser.add_argument('--gif-dither', choices=['sierra2_4a', 'bayer', 'none'], default='bayer',
                        help='Sierra gives smoother gradients; Bayer usually produces smaller files')
    parser.add_argument('--gif-duration', type=float, help='Optional duration after the skipped beginning')
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use('Agg')
    config = load_config(args.config, args.camera) if args.config else load_config(camera=args.camera)
    image = args.image or PROJECT_DIR/config['runtime']['output_dir']/'mission_camera.png'
    suffix = image.stem.removeprefix('mission_camera') if image.stem.startswith('mission_camera') else ''
    snapshot = image.with_name('config_log'+suffix+'.json')
    if not snapshot.is_file():
        snapshot = image.with_suffix('.json')  # Support recordings made before the rename.
    if args.config is None and snapshot.is_file():
        config = load_config(snapshot, args.camera)
    video = args.video or image.with_name('mission_video.mp4')
    if not args.video_only:
        if not image.is_file():
            parser.error(f'No saved camera image at {image}. Run the project first, or pass --image and --camera.')
        generate_figures(image, config, args.output_dir)
    if not args.skip_video:
        if video.is_file():
            video_to_gif(video, args.output_dir/'mission.gif', args.skip_seconds,
                         args.gif_fps, args.gif_width, args.gif_colours, args.gif_duration,
                         args.gif_speed, args.gif_dither)
        elif args.video or args.video_only:
            parser.error(f'Video not found: {video}')
        else:
            print(f'No mission video yet at {video}; GIF conversion skipped.')


if __name__ == '__main__':
    main()
