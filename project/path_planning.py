"""Sparse visibility graphs, boarding ports and A*. Internal map coordinates are pixels."""
from dataclasses import dataclass
import heapq
import cv2
import numpy as np
if __package__:
    from .map import point_is_free, segment_is_free
else:
    from map import point_is_free, segment_is_free


@dataclass
class NavigationGraph:
    terrain: object
    nodes: list
    adjacency: dict
    boarding: list
    points: dict
    land_node_ids: list
    sea_node_ids: list
    passenger_start_id: int
    ferry_start_id: int
    passenger_island: int
    boarding_links: dict


def create_points(terrain, settings):
    boxes, fitted_polygons = terrain.boxes, terrain.polygons
    px_per_cm = terrain.pixels_per_cm
    BOX_SIDE_CM = boxes[0]['side_cm']
    APPROACH_DISTANCE_CM = settings['approach_distance_cm']
    CORNER_EXTRA_CM = settings['corner_extra_cm']
    sea_clearance_cm = terrain.clearance_cm
    if APPROACH_DISTANCE_CM <= sea_clearance_cm:
        raise ValueError('Approach distance must exceed the common robot radius plus margin.')
    land_free, sea_free, sea_clearance = terrain.land_free, terrain.sea_free, terrain.sea_clearance
    height, width = sea_free.shape
    box_side_px = BOX_SIDE_CM * px_per_cm
    approach_px = APPROACH_DISTANCE_CM * px_per_cm
    corner_offset_px = (sea_clearance_cm + CORNER_EXTRA_CM) * px_per_cm
    neighbour_tolerance_px = max(1.0, 0.01 * box_side_px)

    land_points = [
        {
            "id": index,
            "island": box["island"],
            "xy_px": np.asarray(box["center_px"], dtype=float),
        }
        for index, box in enumerate(boxes)
    ]

    land_edges = []
    external_edges = []
    sea_points = []
    boarding = []
    rejected_points = []


    def add_sea_candidate(point, kind):
        point = np.asarray(point, dtype=float)

        if not point_is_free(point, sea_free):
            x, y = np.rint(point).astype(int)

            if 0 <= x < width and 0 <= y < height:
                reason = (
                    f"Clearance {sea_clearance[y, x]:.1f} cm; "
                    f"required {sea_clearance_cm:.1f} cm "
                    "(inflated-mask test)"
                )
            else:
                reason = "Outside image"

            rejected_points.append({
                "xy_px": point,
                "kind": kind,
                "reason": reason,
            })
            return None

        node_id = len(sea_points)
        sea_points.append({
            "id": node_id,
            "xy_px": point,
            "kind": kind,
        })
        return node_id


    # Shared box edges define land connections.
    for index, box in enumerate(boxes):
        center = land_points[index]["xy_px"]
        corners = np.asarray(box["corners_px"], dtype=float)

        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            midpoint = (a + b) / 2
            normal = midpoint - center
            normal /= np.linalg.norm(normal)

            expected_center = center + box_side_px * normal

            neighbours = [
                point["id"]
                for point in land_points
                if point["id"] != index
                and point["island"] == box["island"]
                and np.linalg.norm(
                    point["xy_px"] - expected_center
                ) <= neighbour_tolerance_px
            ]

            if neighbours:
                neighbour = neighbours[0]
                if index < neighbour and segment_is_free(
                    center, land_points[neighbour]["xy_px"], land_free
                ):
                    land_edges.append((index, neighbour))
            else:
                external_edges.append({
                    "land_id": index,
                    "island": box["island"],
                    "midpoint_px": midpoint,
                    "normal": normal,
                })


    # Corners of the fitted square union shifted outwards into the sea.
    for polygon in fitted_polygons:
        polygon = np.asarray(polygon, dtype=float)
        next_vertices = np.roll(polygon, -1, axis=0)
        edges = next_vertices - polygon
        lengths = np.linalg.norm(edges, axis=1)

        if np.any(lengths == 0):
            continue

        directions = edges / lengths[:, None]
        signed_area = 0.5 * np.sum(
            polygon[:, 0] * next_vertices[:, 1]
            - next_vertices[:, 0] * polygon[:, 1]
        )
        if abs(signed_area) < 1e-6:
            continue

        outward = np.sign(signed_area) * np.column_stack([
            directions[:, 1], -directions[:, 0]
        ])

        for index, vertex in enumerate(polygon):
            n1, n2 = outward[index - 1], outward[index]
            denominator = 1 + np.dot(n1, n2)

            if denominator > 1e-6:
                candidate = vertex + corner_offset_px * (n1 + n2) / denominator
                add_sea_candidate(candidate, "corner")


    # Boarding approaches along external square-edge normals.
    for edge in external_edges:
        land_position = land_points[edge["land_id"]]["xy_px"]

        if not point_is_free(land_position, land_free):
            continue

        candidate = edge["midpoint_px"] + approach_px * edge["normal"]
        sea_id = add_sea_candidate(candidate, "boarding")

        if sea_id is not None:
            boarding.append({
                **edge,
                "sea_id": sea_id,
                "land_xy_px": land_position,
                "sea_xy_px": sea_points[sea_id]["xy_px"],
            })



    return dict(land_points=land_points, land_edges=land_edges, sea_points=sea_points,
                boarding=boarding, rejected=rejected_points)


def build_graph(terrain, robot_starts_px, settings):
    points = create_points(terrain, settings)
    land_points, land_edges = points['land_points'], points['land_edges']
    sea_points, boarding = points['sea_points'], points['boarding']
    boxes, land_free, sea_free = terrain.boxes, terrain.land_free, terrain.sea_free
    _, sea_regions = cv2.connectedComponents(sea_free.astype(np.uint8), connectivity=8)
    if not point_is_free(robot_starts_px['ferry'], sea_free):
        raise ValueError('Ferry start is outside accessible sea. Check the pose, clearance and segmentation.')
    if not point_is_free(robot_starts_px['explorer'], land_free):
        raise ValueError('Passenger start is outside the land mask.')
    containing_boxes = [
        index for index, box in enumerate(boxes)
        if cv2.pointPolygonTest(np.float32(box['corners_px']),
                               tuple(map(float, robot_starts_px['explorer'])), False) >= 0
    ]
    if not containing_boxes:
        raise ValueError('Passenger is outside the fitted squares. Check the box fit and camera position estimate.')
    passenger_islands = {boxes[index]['island'] for index in containing_boxes}
    if len(passenger_islands) != 1:
        raise ValueError('Passenger position overlaps multiple fitted islands.')
    passenger_island = passenger_islands.pop()
    nodes = []
    graph = {}
    boarding_links = {}

    def add_node(point, domain, **metadata):
        node_id = len(nodes)
        nodes.append({'xy_px': np.asarray(point, dtype=float), 'domain': domain, **metadata})
        graph[node_id] = {}
        return node_id

    def connect(a, b, bidirectional=True):
        cost = float(np.linalg.norm(nodes[a]['xy_px'] - nodes[b]['xy_px']))
        graph[a][b] = cost
        if bidirectional:
            graph[b][a] = cost
    land_node_ids = [add_node(point['xy_px'], 'land', island=point['island']) for point in land_points]
    for a, b in land_edges:
        connect(land_node_ids[a], land_node_ids[b])
    sea_node_ids = [add_node(point['xy_px'], 'sea', kind=point['kind']) for point in sea_points]
    ferry_start_id = add_node(robot_starts_px['ferry'], 'sea', kind='start')
    sea_node_ids.append(ferry_start_id)
    passenger_start_id = add_node(robot_starts_px['explorer'], 'land', island=passenger_island, kind='start')
    for box_index in containing_boxes:
        target = land_node_ids[box_index]
        if segment_is_free(robot_starts_px['explorer'], nodes[target]['xy_px'], land_free):
            connect(passenger_start_id, target)
    if not graph[passenger_start_id]:
        raise ValueError('Passenger cannot reach its containing square centre.')
    for position, a in enumerate(sea_node_ids):
        pa = nodes[a]['xy_px']
        xa, ya = np.rint(pa).astype(int)
        for b in sea_node_ids[position + 1:]:
            pb = nodes[b]['xy_px']
            xb, yb = np.rint(pb).astype(int)
            if sea_regions[ya, xa] != sea_regions[yb, xb]:
                continue
            if segment_is_free(pa, pb, sea_free):
                connect(a, b)
    for transfer in boarding:
        if transfer['island'] != passenger_island:
            continue
        sea_id = sea_node_ids[transfer['sea_id']]
        land_id = land_node_ids[transfer['land_id']]
        connect(sea_id, land_id, bidirectional=False)
        boarding_links[sea_id, land_id] = transfer
    return NavigationGraph(terrain, nodes, graph, boarding, points, land_node_ids,
                           sea_node_ids, passenger_start_id, ferry_start_id,
                           passenger_island, boarding_links)


def astar(nodes, graph, start, goal):

    def heuristic(node):
        return float(np.linalg.norm(nodes[node]['xy_px'] - nodes[goal]['xy_px']))
    queue = [(heuristic(start), 0.0, start)]
    costs = {start: 0.0}
    parent = {}
    while queue:
        _, cost, current = heapq.heappop(queue)
        if cost > costs[current]:
            continue
        if current == goal:
            path = [current]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return (path[::-1], cost)
        for neighbour, edge_cost in graph[current].items():
            candidate = cost + edge_cost
            if candidate < costs.get(neighbour, float('inf')):
                costs[neighbour] = candidate
                parent[neighbour] = current
                heapq.heappush(queue, (candidate + heuristic(neighbour), candidate, neighbour))
    raise ValueError('No route found. Inspect rejected approaches, sea clearance, land connections and robot starts.')

def route_or_none(route_nodes, adjacency, start, goal):
    try:
        return astar(route_nodes, adjacency, start, goal)
    except ValueError:
        return None

def plan_mission(network, pizza_px):
    nodes, graph = network.nodes, network.adjacency
    boxes, boarding = network.terrain.boxes, network.boarding
    land_node_ids, sea_node_ids = network.land_node_ids, network.sea_node_ids
    passenger_start_id, ferry_start_id = network.passenger_start_id, network.ferry_start_id
    passenger_island = network.passenger_island
    pizza = np.asarray(pizza_px, float)
    pizza_boxes = [i for i, box in enumerate(boxes)
                   if cv2.pointPolygonTest(np.float32(box['corners_px']), tuple(map(float, pizza)), False) >= 0]
    if not pizza_boxes:
        raise ValueError('Pizza marker is outside the fitted boxes; check segmentation.')
    pizza_box = min(pizza_boxes, key=lambda i: np.linalg.norm(boxes[i]['center_px'] - pizza))
    pizza_island = boxes[pizza_box]['island']
    if pizza_island == passenger_island:
        raise ValueError('Pizza and passenger are on the same island; no ferry transfer is needed.')
    land_graph = {i: {j: cost for j, cost in graph[i].items() if nodes[j]['domain'] == 'land'}
                  for i in range(len(nodes)) if nodes[i]['domain'] == 'land'}
    sea_graph = {i: {j: cost for j, cost in graph[i].items() if nodes[j]['domain'] == 'sea'}
                 for i in range(len(nodes)) if nodes[i]['domain'] == 'sea'}
    pickup_routes, landing_routes = ({}, {})
    for index, port in enumerate(boarding):
        land_id = land_node_ids[port['land_id']]
        if port['island'] == passenger_island:
            walk = route_or_none(nodes, land_graph, passenger_start_id, land_id)
            boat = route_or_none(nodes, sea_graph, ferry_start_id, sea_node_ids[port['sea_id']])
            if walk is not None and boat is not None:
                pickup_routes[index] = (walk, boat)
        elif port['island'] == pizza_island:
            walk = route_or_none(nodes, land_graph, land_id, land_node_ids[pizza_box])
            if walk is not None:
                landing_routes[index] = walk
    best = None
    for pickup_id, (walk, boat) in pickup_routes.items():
        for landing_id, final_walk in landing_routes.items():
            crossing = route_or_none(nodes, sea_graph,
                                     sea_node_ids[boarding[pickup_id]['sea_id']],
                                     sea_node_ids[boarding[landing_id]['sea_id']])
            if crossing is None:
                continue
            cost = walk[1] + boat[1] + crossing[1] + final_walk[1]
            if best is None or cost < best['cost_px']:
                best = {
                    'cost_px': cost,
                    'pickup': dict(boarding[pickup_id]),
                    'landing': dict(boarding[landing_id]),
                    'paths_px': {
                        'explorer_pickup': np.array([nodes[i]['xy_px'] for i in walk[0]]),
                        'ferry_pickup': np.array([nodes[i]['xy_px'] for i in boat[0]]),
                        'transport': np.array([nodes[i]['xy_px'] for i in crossing[0]]),
                        'final_walk': np.array([nodes[i]['xy_px'] for i in final_walk[0]]),
                    },
                    'pizza_px': pizza,
                    'pizza_island': pizza_island,
                }
    if best is None:
        raise ValueError(
            f'No complete route: {len(pickup_routes)} reachable pickup ports, '
            f'{len(landing_routes)} drop-off ports connected to the pizza. '
            'Check land connections and connectivity in the existing sea graph.'
        )
    best["cost_cm"] = best["cost_px"]/network.terrain.pixels_per_cm
    return best

def accessible_space(free_mask, obstacles, pixels_per_cm, robot_clearance_cm,
                     world_to_pixel, domain='sea', island=None):
    """Copy accessible terrain and exclude remembered obstacles with robot clearance.

    Callers supply unexpired obstacles. Shared by recovery A* and the live overlay.
    """
    free = np.asarray(free_mask, dtype=np.uint8).copy()
    for obstacle in obstacles:
        if obstacle['domain'] != domain or (domain == 'land' and obstacle['island'] != island):
            continue
        centre = tuple(np.rint(world_to_pixel(obstacle['centre_cm'])).astype(int))
        radius = int(np.ceil((obstacle['radius_cm']+robot_clearance_cm)*pixels_per_cm))
        cv2.circle(free, centre, radius, 0, -1)
    return free > 0


def _prepare_recovery_graph(nodes, graph, domain, island, free_mask, obstacles,
                            pixels_per_cm, robot_clearance_cm, world_to_pixel,
                            segment_is_free, settings):
    """Filter the shared graph and add obstacle-ring nodes once per planning pass."""
    terrain = np.asarray(free_mask, bool)
    free = accessible_space(terrain, obstacles, pixels_per_cm, robot_clearance_cm,
                            world_to_pixel, domain, island)
    rings = []
    for obstacle in obstacles:
        if obstacle['domain'] != domain or (domain == 'land' and obstacle['island'] != island):
            continue
        centre = world_to_pixel(obstacle['centre_cm'])
        radius = (obstacle['radius_cm'] + robot_clearance_cm) * pixels_per_cm
        angles = np.linspace(0, 2 * np.pi, int(settings['obstacle_nodes']), endpoint=False)
        ring_radius = (radius + settings['obstacle_node_margin_cm'] * pixels_per_cm) / np.cos(np.pi / len(angles))
        rings.extend(centre + ring_radius * np.column_stack([np.cos(angles), np.sin(angles)]))

    def is_free(point):
        x, y = np.rint(point).astype(int)
        return 0 <= x < free.shape[1] and 0 <= y < free.shape[0] and free[y, x]

    allowed = [i for i, node in enumerate(nodes) if node['domain'] == domain
               and (domain != 'land' or node.get('island') == island) and is_free(node['xy_px'])]
    remap = {old: new for new, old in enumerate(allowed)}
    route_nodes = [dict(xy_px=np.asarray(nodes[i]['xy_px'], float)) for i in allowed]
    adjacency = {i: {} for i in range(len(route_nodes))}
    for a in allowed:
        for b, cost in graph[a].items():
            if b in remap and segment_is_free(nodes[a]['xy_px'], nodes[b]['xy_px'], free):
                adjacency[remap[a]][remap[b]] = cost
    additions = [np.asarray(point, float) for point in rings if is_free(point)]
    for point in additions:
        index = len(route_nodes)
        route_nodes.append(dict(xy_px=point))
        adjacency[index] = {}
        for other in range(index):
            target = route_nodes[other]['xy_px']
            if segment_is_free(point, target, free):
                cost = float(np.linalg.norm(point - target))
                adjacency[index][other] = adjacency[other][index] = cost
    return terrain, free, route_nodes, adjacency


def recovery_path(nodes, graph, start_px, goal_px, domain, island, free_mask,
                  obstacles, pixels_per_cm, robot_clearance_cm, world_to_pixel,
                  astar, segment_is_free, settings, physical_free=None, cache=None):
    """Add current endpoints to the same terrain/obstacle graph and run A*.

    A cache belongs to one port-comparison pass; never reuse it after obstacles or
    terrain change. Only endpoint nodes and edges are copied for each search.
    """
    key = (domain, island)
    if cache is None or key not in cache:
        prepared = _prepare_recovery_graph(
            nodes, graph, domain, island, free_mask, obstacles, pixels_per_cm,
            robot_clearance_cm, world_to_pixel, segment_is_free, settings)
        if cache is not None:
            cache[key] = prepared
    else:
        prepared = cache[key]
    terrain, free, base_nodes, base_adjacency = prepared

    def is_free(point):
        x, y = np.rint(point).astype(int)
        return 0 <= x < free.shape[1] and 0 <= y < free.shape[0] and free[y, x]

    # The EKF can place the robot inside the inflated clearance margin. Keep its
    # actual pose as the first waypoint and reconnect through one short escape
    # segment. Only that segment relaxes clearance; it cannot cross fitted land.
    original_start = np.asarray(start_px, float).copy()
    escaping = False
    if not is_free(start_px) and is_free(goal_px) and physical_free is not None:
        x, y = np.rint(start_px).astype(int)
        physical = np.asarray(physical_free, bool)
        inside = 0 <= x < free.shape[1] and 0 <= y < free.shape[0]
        if inside and physical[y, x]:
            _, regions = cv2.connectedComponents(free.astype(np.uint8), connectivity=8)
            gx, gy = np.rint(goal_px).astype(int)
            reachable = regions == regions[gy, gx]
            # Boundary pixels only, not a new regular sea grid.
            rim = free & (cv2.erode(free.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
            candidates = np.argwhere(rim & reachable)[:, ::-1]
            order = np.argsort(np.linalg.norm(candidates-original_start, axis=1))
            for candidate in candidates[order]:
                if segment_is_free(original_start, candidate, physical):
                    start_px, escaping = candidate.astype(float), True
                    break
    if not is_free(start_px) or not is_free(goal_px):
        details = []
        for name, point in (('start', start_px), ('goal', goal_px)):
            if is_free(point):
                continue
            x, y = np.rint(point).astype(int)
            if not (0 <= x < free.shape[1] and 0 <= y < free.shape[0]):
                cause = 'outside map image'
            elif not terrain[y, x]:
                cause = 'outside accessible terrain (static clearance mask)'
            else:
                cause = 'inside an estimated temporary obstacle footprint'
            details.append(f'{name} ({x}, {y} px): {cause}')
        raise ValueError('Avoidance recovery pose or goal is blocked. ' + '; '.join(details))
    route_nodes = list(base_nodes)
    adjacency = {i: dict(edges) for i, edges in base_adjacency.items()}
    first = len(route_nodes)
    additions = [np.asarray(start_px, float), np.asarray(goal_px, float)]
    for point in additions:
        index = len(route_nodes)
        route_nodes.append(dict(xy_px=point))
        adjacency[index] = {}
        for other in range(index):
            target = route_nodes[other]['xy_px']
            if segment_is_free(point, target, free):
                cost = float(np.linalg.norm(point - target))
                adjacency[index][other] = adjacency[other][index] = cost
    try:
        path, _ = astar(route_nodes, adjacency, first, first + 1)
    except ValueError as exc:
        raise ValueError('No A* recovery route after avoidance; the robot remains stopped.') from exc
    result = np.array([route_nodes[i]['xy_px'] for i in path])
    if escaping:
        distance_cm = np.linalg.norm(original_start-result[0])/pixels_per_cm
        print(f'A* recovery: {distance_cm:.1f} cm escape from the clearance margin.', flush=True)
        result = np.vstack([original_start, result])
    return result


def replan_path(network, geometry, pose_cm_deg, goal_px, domain='sea', island=None,
                obstacles=(), settings=None, cache=None):
    settings = settings or {'obstacle_nodes': 16, 'obstacle_node_margin_cm': 1.5}
    free = network.terrain.sea_free
    if domain == 'land':
        mask = np.zeros_like(network.terrain.mask)
        for box in network.terrain.boxes:
            if box['island'] == island:
                cv2.fillConvexPoly(mask, np.rint(box['corners_px']).astype(np.int32), 255)
        free = mask>0
    return recovery_path(network.nodes, network.adjacency,
        geometry.world_to_pixel(pose_cm_deg[:2]), goal_px, domain, island, free,
        obstacles, geometry.pixels_per_cm, network.terrain.clearance_cm,
        geometry.world_to_pixel, astar, segment_is_free, settings,
        physical_free=network.terrain.mask == 0 if domain == 'sea' else None, cache=cache)


def plan_remaining_mission(network, geometry, poses, previous_plan, phase,
                           obstacles=(), settings=None):
    """Reconsider ports after avoidance, using current EKF poses and the same graph.

    Before pickup, minimize passenger walk + ferry pickup + crossing + final walk.
    Once aboard, minimize the remaining crossing + final walk. Virtual boarding
    links are never used as ordinary movement edges.
    """
    if phase not in ('RENDEZVOUS', 'TRANSPORT'):
        raise ValueError(f'Cannot change mission ports during {phase}.')
    cache = {}
    pizza_island = previous_plan['pizza_island']
    pizza_goal = previous_plan['paths_px']['final_walk'][-1]

    def route(start_cm, goal_px, domain='sea', island=None):
        try:
            path = replan_path(network, geometry, np.r_[start_cm[:2], 0.], goal_px,
                               domain, island, obstacles, settings, cache=cache)
        except ValueError:
            return None
        cost = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        return path, cost

    landings = []
    for port in network.boarding:
        if port['island'] == pizza_island:
            walk = route(geometry.pixel_to_world(port['land_xy_px']),
                         pizza_goal, 'land', pizza_island)
            if walk is not None:
                landings.append((port, walk))

    best = None
    if phase == 'TRANSPORT':
        for landing, (walk, walk_cost) in landings:
            crossing = route(poses['ferry'], landing['sea_xy_px'])
            if crossing is None:
                continue
            path, crossing_cost = crossing
            cost = crossing_cost+walk_cost
            if best is None or cost < best['cost_px']:
                paths = dict(previous_plan['paths_px'], transport=path, final_walk=walk)
                best = dict(previous_plan, landing=dict(landing), paths_px=paths, cost_px=cost)
    else:
        for pickup in network.boarding:
            if pickup['island'] != network.passenger_island:
                continue
            walk = route(poses['explorer'], pickup['land_xy_px'], 'land', network.passenger_island)
            boat = route(poses['ferry'], pickup['sea_xy_px'])
            if walk is None or boat is None:
                continue
            for landing, (final_walk, final_cost) in landings:
                crossing = route(geometry.pixel_to_world(pickup['sea_xy_px']), landing['sea_xy_px'])
                if crossing is None:
                    continue
                cost = walk[1]+boat[1]+crossing[1]+final_cost
                if best is None or cost < best['cost_px']:
                    paths = dict(explorer_pickup=walk[0], ferry_pickup=boat[0],
                                 transport=crossing[0], final_walk=final_walk)
                    best = dict(previous_plan, pickup=dict(pickup), landing=dict(landing),
                                paths_px=paths, cost_px=cost)
    if best is None:
        raise ValueError('No remaining mission route through the available boarding ports; '
                         'waiting for a reachable pickup/drop-off combination.')
    best['cost_cm'] = best['cost_px']/network.terrain.pixels_per_cm
    return best
