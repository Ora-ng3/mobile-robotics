"""Collision-checked roadmaps, A*, shoreline docks and complete mission selection."""
from dataclasses import dataclass
from heapq import heappush, heappop
from itertools import combinations
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .mapping import point_is_free, segment_is_free, ellipse, collision_masks


@dataclass
class Roadmap:
    nodes: np.ndarray
    adjacency: list
    terminal_indices: dict


def build_roadmap(blocked, terminals, scale, config):
    p = config['planning']
    nodes, indices, terminal_indices = [], {}, {}

    def add(point):
        key = tuple(np.round(point,3))
        if key not in indices:
            indices[key] = len(nodes)
            nodes.append(np.asarray(point,float))
        return indices[key]

    for name,point in terminals.items():
        if not point_is_free(point,blocked):
            raise ValueError(f'Terminal {name} is outside the accessible centre mask')
        terminal_indices[name] = add(point)
    step = max(2,int(round(p['grid_mm']*scale)))
    for y in range(step//2,blocked.shape[0],step):
        for x in range(step//2,blocked.shape[1],step):
            if blocked[y,x]==0:
                add([x,y])
    # Boundary-derived nodes complement the grid, especially near narrow corners.
    proposal_mask = cv2.dilate(blocked,ellipse(p['node_offset_mm']*scale))
    lines = cv2.HoughLinesP(cv2.Canny(proposal_mask,50,150),1,np.pi/180,20,
                            minLineLength=p['hough_min_length_mm']*scale,
                            maxLineGap=p['hough_gap_mm']*scale)
    if lines is not None:
        for point in lines.reshape(-1,2):
            if point_is_free(point,blocked):
                add(point)
        # Intersections near finite segments propose corners missed by endpoints.
        for first,second in combinations(lines.reshape(-1,2,2).astype(float),2):
            a,b = first;c,d = second
            u,v = b-a,d-c
            matrix = np.column_stack((u,-v))
            if abs(np.linalg.det(matrix))<.3*np.linalg.norm(u)*np.linalg.norm(v):
                continue
            t,s = np.linalg.solve(matrix,c-a)
            if -.1<=t<=1.1 and -.1<=s<=1.1:
                point = a+t*u
                if point_is_free(point,blocked):
                    add(point)
    nodes = np.array(nodes)
    adjacency = [[] for _ in nodes]
    tree = cKDTree(nodes)
    _,near = tree.query(nodes,k=min(len(nodes),p['neighbors']+1))
    seen = set()
    for i,neighbors in enumerate(np.atleast_2d(near)):
        for j in np.atleast_1d(neighbors):
            j = int(j)
            edge = tuple(sorted((i,j)))
            if i==j or edge in seen:
                continue
            seen.add(edge)
            if segment_is_free(nodes[i],nodes[j],blocked):
                cost = float(np.linalg.norm(nodes[i]-nodes[j]))/scale
                adjacency[i].append((j,cost))
                adjacency[j].append((i,cost))
    return Roadmap(nodes,adjacency,terminal_indices)


def search(graph, start, goal=None, scale=1., astar=True):
    """A* for one goal; Dijkstra for distances to every dock from one start."""
    distance = {start:0.}
    parent,explored = {},set()
    heap = [(0.,0.,start)]
    while heap:
        _,cost,node = heappop(heap)
        if node in explored or cost>distance[node]:
            continue
        explored.add(node)
        if node==goal:
            break
        for neighbor,length in graph.adjacency[node]:
            candidate = cost+length
            if candidate < distance.get(neighbor,np.inf):
                distance[neighbor] = candidate
                parent[neighbor] = node
                heuristic = (np.linalg.norm(graph.nodes[neighbor]-graph.nodes[goal])/scale
                             if goal is not None and astar else 0.)
                heappush(heap,(candidate+heuristic,candidate,neighbor))
    return distance,parent,explored


def reconstruct(graph, start, goal, parent):
    if start!=goal and goal not in parent:
        return None
    path = [goal]
    while path[-1]!=start:
        path.append(parent[path[-1]])
    return graph.nodes[path[::-1]]


def astar_path(graph, start, goal, scale):
    distance,parent,explored = search(graph,start,goal,scale)
    return reconstruct(graph,start,goal,parent),distance.get(goal,np.inf),explored


def nearest_free(point, mask, scale, limit_mm):
    if point_is_free(point,mask):
        return np.asarray(point,float),0.
    y,x = np.where(mask==0)
    if not len(x):
        raise ValueError('No accessible space')
    distances = (x-point[0])**2+(y-point[1])**2
    i = int(np.argmin(distances))
    displacement = np.sqrt(distances[i])/scale
    if displacement>limit_mm:
        raise ValueError(f'Pose is {displacement:.1f} mm outside accessible space; check sizes and segmentation')
    return np.array([x[i],y[i]],float),float(displacement)


def shoreline_docks(terrain, masks, reference, config):
    p,robots = config['planning'],config['robots']
    scale = reference.pixels_per_mm
    docks = []
    probe = p['shore_probe_mm']*scale
    land = terrain['land']
    for line in terrain['lines']:
        a,b = line.reshape(2,2).astype(float)
        length = np.linalg.norm(b-a)
        tangent = (b-a)/length
        for distance in np.linspace(0,length,max(2,int(length/(p['shore_step_mm']*scale))+1)):
            q = a+distance*tangent
            for normal in [np.array([-tangent[1],tangent[0]]),np.array([tangent[1],-tangent[0]])]:
                inside,outside = np.rint([q-probe*normal,q+probe*normal]).astype(int)
                if not all(0<=x<land.shape[1] and 0<=y<land.shape[0] for x,y in [inside,outside]):
                    continue
                island = int(terrain['islands'][inside[1],inside[0]])
                if island==0 or land[outside[1],outside[0]]!=0:
                    continue
                if any(d['island']==island and np.linalg.norm(q-d['shore'])<p['shore_step_mm']*scale*.8 for d in docks):
                    continue
                dock,waiting = {},{}
                valid = True
                for role,sign,radius in [('traveler',-1,robots['traveler']['radius_mm']),
                                          ('ferry',1,p['loaded_radius_mm'])]:
                    dock[role] = q+sign*(radius+p['dock_clearance_mm'])*scale*normal
                    waiting[role] = q+sign*(radius+p['margin_mm']+p['waiting_extra_mm'])*scale*normal
                    mask_role = 'loaded' if role=='ferry' else role
                    if (not point_is_free(waiting[role],masks[mask_role]['navigation']) or
                            not segment_is_free(waiting[role],dock[role],masks[mask_role]['physical'])):
                        valid = False
                gap = np.linalg.norm(dock['ferry']-dock['traveler'])/scale-sum(r['radius_mm'] for r in robots.values())
                if valid and 0<=gap<=p['max_transfer_gap_mm']:
                    docks.append(dict(shore=q,normal=normal,island=island,dock=dock,waiting=waiting,gap_mm=gap))
    # Bound computation while keeping candidates distributed around each island.
    selected = []
    for island in sorted({d['island'] for d in docks}):
        group = [d for d in docks if d['island']==island]
        indices = np.linspace(0,len(group)-1,min(len(group),p['max_docks_per_island'])).astype(int)
        selected.extend(group[i] for i in indices)
    return selected


def simplify(path, blocked):
    """Remove unnecessary waypoints only when the whole shortcut is collision-free."""
    result = [path[0]]
    i = 0
    while i<len(path)-1:
        j = len(path)-1
        while j>i+1 and not segment_is_free(path[i],path[j],blocked):
            j -= 1
        result.append(path[j]);i=j
    return np.array(result)


def plan_mission(terrain, reference, observations, config):
    for role in ('traveler','ferry','pizzeria'):
        if observations.get(role) is None:
            raise ValueError(f'Missing pose for {role}')
    masks = collision_masks(terrain,reference,config)
    scale,p = reference.pixels_per_mm,config['planning']
    points,adjustments = {},{}
    for role,mask_role in [('traveler','traveler'),('ferry','ferry'),('pizzeria','traveler')]:
        point = reference.to_pixels(observations[role]['pose'][:2])
        try:
            points[role],adjustments[role] = nearest_free(point,masks[mask_role]['navigation'],scale,p['max_pose_snap_mm'])
        except ValueError as exc:
            xy = observations[role]['pose'][:2]
            kind = 'sea' if role=='ferry' else 'land'
            raise ValueError(f'{role} (marker {config["markers"][role]["id"]}, '
                             f'XY={xy[0]:.0f}, {xy[1]:.0f} mm; needs {kind}): {exc}. '
                             'See Planning diagnostics for detected land and pose alignment') from exc
    def island_at(point):
        x,y = np.rint(point).astype(int)
        return int(terrain['islands'][y,x])
    start_island,goal_island = island_at(points['traveler']),island_at(points['pizzeria'])
    if start_island==goal_island:
        raise ValueError('The Traveler and pizzeria must be on different islands for this ferry mission')
    docks = shoreline_docks(terrain,masks,reference,config)
    pickup = [i for i,d in enumerate(docks) if d['island']==start_island]
    dropoff = [i for i,d in enumerate(docks) if d['island']==goal_island]
    if not pickup or not dropoff:
        raise ValueError('No valid boarding/disembarking docks; inspect masks, footprints and transfer gap')
    terminals = {'traveler':{'start':points['traveler'],'goal':points['pizzeria']},
                 'ferry':{'start':points['ferry']},'loaded':{}}
    for i,dock in enumerate(docks):
        terminals['traveler'][str(i)] = dock['waiting']['traveler']
        terminals['ferry'][str(i)] = dock['waiting']['ferry']
        terminals['loaded'][str(i)] = dock['waiting']['ferry']
    graphs = {role:build_roadmap(masks[role]['navigation'],terms,scale,config)
              for role,terms in terminals.items()}
    distances = {}
    for role,start in [('traveler','start'),('traveler','goal'),('ferry','start')]:
        graph = graphs[role]
        distances[(role,start)] = search(graph,graph.terminal_indices[start],astar=False)[0]
    candidates = []
    for i in pickup:
        loaded = graphs['loaded']
        transport_distances = search(loaded,loaded.terminal_indices[str(i)],astar=False)[0]
        for j in dropoff:
            costs = [distances[('traveler','start')].get(graphs['traveler'].terminal_indices[str(i)],np.inf),
                     distances[('ferry','start')].get(graphs['ferry'].terminal_indices[str(i)],np.inf),
                     transport_distances.get(loaded.terminal_indices[str(j)],np.inf),
                     distances[('traveler','goal')].get(graphs['traveler'].terminal_indices[str(j)],np.inf)]
            costs = np.array(costs)
            # Each waiting-to-dock approach is part of the complete route cost.
            costs[0] += np.linalg.norm(docks[i]['waiting']['traveler']-docks[i]['dock']['traveler'])/scale
            costs[1] += np.linalg.norm(docks[i]['waiting']['ferry']-docks[i]['dock']['ferry'])/scale
            costs[2] += sum(np.linalg.norm(docks[k]['waiting']['ferry']-docks[k]['dock']['ferry'])/scale for k in [i,j])
            costs[3] += np.linalg.norm(docks[j]['waiting']['traveler']-docks[j]['dock']['traveler'])/scale
            if np.all(np.isfinite(costs)):
                candidates.append(dict(pickup=i,dropoff=j,costs_mm=costs,total_mm=float(costs.sum())))
    if not candidates:
        raise ValueError('No complete mission connects both islands with the loaded footprint')
    best = min(candidates,key=lambda item:item['total_mm'])
    boarding,landing = docks[best['pickup']],docks[best['dropoff']]

    def route(role,start,goal,before=None,after=None):
        graph = graphs[role]
        path,_,_ = astar_path(graph,graph.terminal_indices[start],graph.terminal_indices[goal],scale)
        path = simplify(path,masks[role]['navigation'])
        if before is not None:
            path = np.vstack([before,path])
        if after is not None:
            path = np.vstack([path,after])
        return reference.to_world(path)

    paths = {
        'traveler_pickup':route('traveler','start',str(best['pickup']),after=boarding['dock']['traveler']),
        'ferry_pickup':route('ferry','start',str(best['pickup']),after=boarding['dock']['ferry']),
        'transport':route('loaded',str(best['pickup']),str(best['dropoff']),
                          before=boarding['dock']['ferry'],after=landing['dock']['ferry']),
        'traveler_final':route('traveler',str(best['dropoff']),'goal',before=landing['dock']['traveler']),
    }
    heading = lambda d:float(np.arctan2(-d['normal'][1],d['normal'][0]))
    headings = dict(traveler_pickup=heading(boarding),ferry_pickup=float((heading(boarding)+np.pi)%(2*np.pi)),
                    transport=float((heading(landing)+np.pi)%(2*np.pi)))
    return dict(paths=paths,headings=headings,best=best,candidates=candidates,docks=docks,
                boarding=boarding,landing=landing,graphs=graphs,masks=masks,
                pose_adjustments_mm=adjustments,starts={r:reference.to_world(q) for r,q in points.items()})
