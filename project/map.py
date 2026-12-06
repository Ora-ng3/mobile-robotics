"""Saturation segmentation, square fitting and navigation terrain. prepare_scene optionally opens a colour picker."""
import json
from pathlib import Path
from dataclasses import dataclass
import cv2
import numpy as np


def cardboard_threshold(bgr, ratio=.7, offset=-.1):
    if not 0 < ratio < 1:
        raise ValueError('Saturation ratio must be between zero and one.')
    colour = np.clip(np.rint(bgr), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(colour[None, None], cv2.COLOR_BGR2HSV)[0, 0]
    return float(np.clip(hsv[1]/255*ratio+offset, 0, 1)), hsv


def sample_colour(image, point_px, radius_px=10):
    """Average BGR pixels in a disk. The caller decides how to obtain the click."""
    x, y = np.rint(point_px).astype(int)
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        raise ValueError('Sample point is outside the image.')
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    zone = (xx-x)**2+(yy-y)**2 <= radius_px**2
    return image[zone].mean(axis=0)


def segment_land(image, detected, geometry, settings, colour_bgr=None):
    colour = settings['cardboard_bgr'] if colour_bgr is None else colour_bgr
    automatic, hsv = cardboard_threshold(colour, settings['saturation_ratio'], settings['saturation_offset'])
    threshold = automatic if settings['saturation_threshold'] is None else settings['saturation_threshold']
    if not 0 <= threshold <= 1:
        raise ValueError('Saturation threshold must be between zero and one.')
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    saturation = cv2.GaussianBlur(saturation, (3, 3), 0)
    raw = np.uint8(saturation/255 > threshold)*255
    values = {m['id']: 255 if m['terrain']=='land' else 0 for m in geometry.markers.values()}
    masked = mask_aruco_terrain(raw, detected, geometry.terrain_transform,
                               geometry.pixels_per_cm, values, settings['marker_margin_cm'])
    radius = settings['morphology_radius_px']
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    clean = cv2.morphologyEx(masked, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    return dict(saturation=saturation, threshold=threshold, automatic_threshold=automatic,
                cardboard_hsv=hsv, threshold_mask=raw, marker_mask=masked, land_mask=clean)


def mask_aruco_terrain(mask, detected, transform, pixels_per_cm, terrain_values, margin_cm=1.0):
    """Replace visible marker footprints with known land/sea, plus a metric margin."""
    if margin_cm < 0:
        raise ValueError('Marker mask margin must be nonnegative.')
    result = mask.copy()
    radius = int(np.ceil(margin_cm * pixels_per_cm))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    for marker_id, value in terrain_values.items():
        if marker_id not in detected:
            continue
        points = cv2.perspectiveTransform(np.float32(detected[marker_id])[None], transform)[0]
        zone = np.zeros_like(result)
        cv2.fillConvexPoly(zone, np.rint(points).astype(np.int32), 255)
        if radius:
            zone = cv2.dilate(zone, kernel)
        result[zone > 0] = value
    return result

def polygon_orientation(polygon):
    """Estimate grid orientation from all edges, weighted by their length."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    direction = np.sum(lengths * np.exp(4j * angles))
    return float(np.degrees(np.angle(direction) / 4))

def fit_grid(mask, side, min_coverage=.65, search_steps=16):
    """Find the grid translation that best matches the island mask."""
    integral = cv2.integral(mask.astype(np.float64) / 255)
    height, width = mask.shape

    def evaluate(offset_x, offset_y):
        xs = np.arange(offset_x, width - side + 1e-09, side)
        ys = np.arange(offset_y, height - side + 1e-09, side)
        xx, yy = np.meshgrid(xs, ys)
        starts = np.column_stack([xx.ravel(), yy.ravel()])
        x0, y0 = np.rint(starts).astype(int).T
        x1, y1 = np.rint(starts + side).astype(int).T
        valid = (x0 >= 0) & (y0 >= 0) & (x1 <= width) & (y1 <= height) & (x1 > x0) & (y1 > y0)
        starts = starts[valid]
        x0, y0 = (x0[valid], y0[valid])
        x1, y1 = (x1[valid], y1[valid])
        areas = (x1 - x0) * (y1 - y0)
        white = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        keep = white / areas >= min_coverage
        score = np.sum(2 * white[keep] - areas[keep])
        return (score, starts[keep])
    step = side / search_steps
    best_score = -np.inf
    best_offset = (0.0, 0.0)
    best_starts = np.empty((0, 2))
    for offset_y in np.arange(search_steps) * step:
        for offset_x in np.arange(search_steps) * step:
            score, starts = evaluate(offset_x, offset_y)
            if score > best_score:
                best_score = score
                best_offset = (offset_x, offset_y)
                best_starts = starts
    offset_x, offset_y = best_offset
    for dy in np.linspace(-step, step, 9):
        for dx in np.linspace(-step, step, 9):
            score, starts = evaluate((offset_x + dx) % side, (offset_y + dy) % side)
            if score > best_score:
                best_score = score
                best_starts = starts
    return best_starts

def fit_boxes(land_mask, pixels_per_cm, settings):
    """Fit one independently oriented 18.5 cm grid to each island silhouette."""
    BOX_SIDE_CM = settings['box_side_cm']
    POLYGON_EPSILON_RATIO = settings['polygon_epsilon_ratio']
    box_side_px = BOX_SIDE_CM*pixels_per_cm
    if box_side_px < 1:
        raise ValueError('Box side must be at least one pixel.')
    contours, _ = cv2.findContours(
        land_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for island_id, contour in enumerate(contours):
        epsilon = POLYGON_EPSILON_RATIO * cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)

        if len(polygon) < 3:
            continue

        angle = np.deg2rad(polygon_orientation(polygon))

        # Each island has its own grid orientation.
        basis = np.array([
            [np.cos(angle), np.sin(angle)],
            [-np.sin(angle), np.cos(angle)],
        ])
        local_polygon = polygon @ basis.T

        # Add enough padding to test every possible grid translation.
        padding = int(np.ceil(box_side_px)) + 2
        offset = padding - local_polygon.min(axis=0)
        extent = np.ceil(
            np.ptp(local_polygon, axis=0) + 2 * padding
        ).astype(int)

        transform = np.column_stack([basis, offset])

        # Score against the island silhouette, rather than its simplified polygon.
        island_mask = np.zeros_like(land_mask)
        cv2.drawContours(island_mask, [contour], -1, 255, cv2.FILLED)

        aligned_mask = cv2.warpAffine(
            island_mask,
            transform,
            tuple(map(int, extent)),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )

        starts = fit_grid(aligned_mask, box_side_px, settings['min_box_coverage'], settings['grid_search_steps'])

        for start in starts:
            corners_local = start + box_side_px * np.array([
                [0, 0], [1, 0], [1, 1], [0, 1],
            ])

            # Convert local grid coordinates back to image coordinates.
            corners = (corners_local - offset) @ basis

            boxes.append({
                "island": island_id,
                "center_px": corners.mean(axis=0),
                "corners_px": corners,
                "angle_deg": np.degrees(angle),
                "side_cm": BOX_SIDE_CM,
            })



    return boxes

def fitted_terrain(boxes, shape, epsilon_px=1.0):
    """Rasterize the union of fitted squares and extract its outer boundaries."""
    mask = np.zeros(shape, dtype=np.uint8)
    for box in boxes:
        corners = np.rint(box['corners_px']).astype(np.int32)
        cv2.fillConvexPoly(mask, corners, 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = [cv2.approxPolyDP(contour, epsilon_px, True).reshape(-1, 2) for contour in contours]
    return (mask, [polygon for polygon in polygons if len(polygon) >= 3])

def inflated_mask(obstacles, radius):
    radius = int(np.ceil(radius))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    blocked = cv2.dilate(obstacles, kernel)
    if radius > 0:
        blocked[:radius] = blocked[-radius:] = 255
        blocked[:, :radius] = blocked[:, -radius:] = 255
    return blocked

def point_is_free(point, free_mask):
    x, y = np.rint(point).astype(int)
    return 0 <= x < free_mask.shape[1] and 0 <= y < free_mask.shape[0] and bool(free_mask[y, x])

def segment_is_free(a, b, free_mask):
    """Check the segment at intervals of at most half a pixel."""
    a, b = (np.asarray(a), np.asarray(b))
    count = max(2, int(np.ceil(np.linalg.norm(b - a) * 2)) + 1)
    samples = np.rint(np.linspace(a, b, count)).astype(int)
    x, y = samples.T
    inside = (x >= 0) & (x < free_mask.shape[1]) & (y >= 0) & (y < free_mask.shape[0])
    return bool(np.all(inside) and np.all(free_mask[y, x]))


@dataclass
class Terrain:
    segmentation: dict
    boxes: list
    mask: np.ndarray
    polygons: list
    sea_free: np.ndarray
    land_free: np.ndarray
    sea_clearance: np.ndarray
    pixels_per_cm: float
    clearance_cm: float


def build_terrain(segmentation, pixels_per_cm, map_settings, planning_settings):
    boxes = fit_boxes(segmentation['land_mask'], pixels_per_cm, map_settings)
    if not boxes:
        raise ValueError('No fitted boxes; inspect segmentation and square coverage.')
    mask, polygons = fitted_terrain(boxes, segmentation['land_mask'].shape,
                                    map_settings['fitted_polygon_epsilon_px'])
    clearance = planning_settings['robot_radius_cm']+planning_settings['margin_cm']
    sea_free = inflated_mask(mask, clearance*pixels_per_cm)==0
    raw_sea = np.pad(np.uint8(mask==0)*255, 1)
    distances = cv2.distanceTransform(raw_sea, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]/pixels_per_cm
    return Terrain(segmentation, boxes, mask, polygons, sea_free, mask>0,
                   distances, pixels_per_cm, clearance)


def prepare_scene(image, calibration, config, sample=False):
    """The same independent steps can be called separately in a notebook."""
    from .camera import MapGeometry, detect_markers
    from .path_planning import build_graph, plan_mission
    from .visualization import choose_cardboard_colour

    detected = detect_markers(image, config['aruco_dictionary'])
    geometry = MapGeometry.from_markers(detected, calibration.new_matrix,
                                       (image.shape[1], image.shape[0]), config)
    observed = geometry.observe(image, config['aruco_dictionary'])
    colour_file = Path(config['_project_dir'])/config['segmentation']['sample_file'].format(camera=config['camera']['active'])
    colour = config['segmentation']['cardboard_bgr']
    if colour_file.is_file():
        colour = json.loads(colour_file.read_text(encoding='utf-8'))['bgr']
    if sample:
        selected = choose_cardboard_colour(observed['image'], config['segmentation']['sample_radius_px'])
        if selected is not None:
            colour = selected.tolist()
            colour_file.parent.mkdir(parents=True, exist_ok=True)
            colour_file.write_text(json.dumps({'bgr': colour}, indent=2)+'\n', encoding='utf-8')
    segmentation = segment_land(observed['image'], detected, geometry, config['segmentation'], colour)
    terrain = build_terrain(segmentation, geometry.pixels_per_cm, config['map'], config['planning'])
    missing = set(config['robots'])-set(observed['poses'])
    if missing:
        raise ValueError(f'Missing initial robot markers: {sorted(missing)}')
    starts = {role: geometry.world_to_pixel(pose[:2]) for role, pose in observed['poses'].items()}
    network = build_graph(terrain, starts, config['planning'])
    pizza_id = config['markers']['pizzeria']['id']
    if pizza_id not in detected:
        raise ValueError(f'Missing pizza marker {pizza_id}.')
    pizza = geometry.marker_points(detected[pizza_id], pizza_id).mean(axis=0)
    plan = plan_mission(network, pizza)
    print(f"Map: {len(terrain.boxes)} boxes, {len(network.nodes)} nodes, "
          f"{len(network.boarding)} ports; route cost {plan['cost_cm']:.1f} cm.")
    print(f"Saturation threshold: {segmentation['threshold']:.3f}; "
          f"cardboard HSV: {segmentation['cardboard_hsv'].tolist()}")
    return geometry, network, plan, observed['image']
