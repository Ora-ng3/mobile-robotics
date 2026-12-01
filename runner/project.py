"""Composable vision, planning and logging entry points for the report and live application."""
import csv
import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from .configuration import project_path
from .vision import CameraGeometry, read_image, wrap
from .mapping import segment_land,collision_masks,point_is_free
from .planning import plan_mission


def prepare_scene(config,recorded=True,image=None):
    profile = config["camera"]["recorded_profile"] if recorded else config["camera"]["active"]
    camera = CameraGeometry(config,profile=profile)
    image = camera.undistort(read_image(config,recorded) if image is None else image)
    roles = camera.select_roles(camera.detect(image),image.shape)
    reference = camera.reference(roles,image.shape)
    return dict(camera=camera,image=image,roles=roles,reference=reference,
                top=reference.warp(image),observations=camera.poses(roles,reference))


def build_project(config,scene=None):
    scene = prepare_scene(config) if scene is None else scene
    terrain = segment_land(scene['top'],scene['roles'],scene['reference'],config)
    plan = plan_mission(terrain,scene['reference'],scene['observations'],config)
    return dict(**scene,terrain=terrain,plan=plan)


def planning_diagnostics(scene,terrain,config):
    """Show the exact frame/masks used for planning, including failed attempts."""
    ref = scene['reference']
    masks = collision_masks(terrain,ref,config)
    image = scene['top'].copy()
    tint = image.copy()
    tint[terrain['land']>0] = (60,170,70)
    image = cv2.addWeighted(image,.55,tint,.45,0)
    for role,colour in [('traveler',(40,220,60)),('ferry',(240,170,40))]:
        free = np.uint8(masks[role]['navigation']==0)*255
        contours,_ = cv2.findContours(free,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image,contours,-1,colour,1)
    report = dict(arena_extent_mm=(ref.maximum-ref.minimum).tolist(),
                  cardboard_bgr=config['segmentation']['cardboard_bgr'],
                  cardboard_hsv=terrain['cardboard_hsv'].tolist(),
                  detected_islands=int(terrain['islands'].max()),poses={})
    for role,observation in scene['observations'].items():
        if observation is None:
            report['poses'][role] = {'error':'Marker not detected'}
            continue
        xy = observation['pose'][:2]
        pixel = ref.to_pixels(xy)
        mask = masks['ferry' if role=='ferry' else 'traveler']['navigation']
        y,x = np.where(mask==0)
        nearest = None
        distance = None
        if len(x):
            distances = np.hypot(x-pixel[0],y-pixel[1])
            i = np.argmin(distances)
            nearest = np.array([x[i],y[i]])
            distance = 0. if point_is_free(pixel,mask) else float(distances[i]/ref.pixels_per_mm)
        marker = scene['roles'][role]
        marker_pixel = cv2.perspectiveTransform(
            marker['corners'].mean(axis=0).astype(np.float32)[None,None],ref.homography)[0,0]
        report['poses'][role] = dict(marker_id=marker['id'],xy_mm=xy.tolist(),
            height_mm=observation['height_mm'],pose_pixel=pixel.tolist(),
            image_marker_pixel=marker_pixel.tolist(),nearest_free_mm=distance,
            nearest_free_xy_mm=None if nearest is None else ref.to_world(nearest).tolist())
        # A cross marks the marker's image location. A circle marks the PnP robot
        # centre; their difference includes marker offset and elevated-plane parallax.
        a = tuple(np.rint(pixel).astype(int));b = tuple(np.rint(marker_pixel).astype(int))
        cv2.drawMarker(image,b,(255,0,255),cv2.MARKER_CROSS,16,2)
        cv2.circle(image,a,7,(0,0,255),2)
        if nearest is not None:
            cv2.line(image,a,tuple(nearest),(0,0,255),2)
        distance_text = 'no free space' if distance is None else f'{distance:.0f} mm to free space'
        cv2.putText(image,f'{role}: {distance_text}',(8,25+24*len(report['poses'])),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
    out = project_path(config['output_dir']);out.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(out/'planning_debug.png'),image)
    (out/'planning_debug.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return image,report


def show_image(image,title='',ax=None):
    if ax is None:
        _,ax = plt.subplots(figsize=(10,6))
    ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB) if image.ndim==3 else image,
              cmap='gray' if image.ndim==2 else None)
    ax.set_title(title);ax.set_axis_off()
    return ax


def plot_plan(project):
    reference,plan = project['reference'],project['plan']
    fig,axes = plt.subplots(1,2,figsize=(14,6))
    for ax in axes:
        show_image(project['top'],'',ax)
    for i,dock in enumerate(plan['docks']):
        axes[0].scatter(*dock['shore'],s=18,color='orange')
        axes[0].text(*dock['shore'],str(i),fontsize=8)
    for name,path in plan['paths'].items():
        pixels = reference.to_pixels(path)
        for ax in axes:
            ax.plot(*pixels.T,linewidth=2,label=name.replace('_',' '))
    for role in ('traveler','ferry'):
        for dock in (plan['boarding'],plan['landing']):
            axes[1].scatter(*dock['waiting'][role],marker='x',s=60)
            axes[1].scatter(*dock['dock'][role],s=30)
    axes[0].set_title('Candidate shores and selected complete mission')
    axes[1].set_title('Waiting poses (crosses) and docking poses (dots)')
    axes[0].legend(fontsize=8);fig.tight_layout()
    return fig


def json_value(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save_plan(project,config):
    out = project_path(config['output_dir']);out.mkdir(parents=True,exist_ok=True)
    plan = project['plan']
    payload = dict(units='mm',frame='bottom_left_x_right_y_up_theta_ccw_rad',
                   paths=plan['paths'],headings=plan['headings'],selection=plan['best'],
                   pose_adjustments_mm=plan['pose_adjustments_mm'],
                   transfer_mode='operator confirmation in live operation')
    path = out/'mission_plan.json'
    path.write_text(json.dumps(payload,default=json_value,indent=2),encoding='utf-8')
    return path




def save_log(rows,config,name='live_log.csv'):
    path = project_path(config['output_dir'])/name
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    return path


